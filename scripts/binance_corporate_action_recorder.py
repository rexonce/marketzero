"""Forward recorder for Binance bStock/equity-perp corporate-action announcements.

The public CMS has no official latency or stability guarantees, so this tape is a
best-effort operational warning feed rather than proof that no action exists.
New or revised article versions are appended immutably with a content hash.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from scripts.parse_binance_special_dividends import parse_special_dividend_notices

CATALOG_URL = "https://www.binance.com/bapi/composite/v1/public/cms/article/catalog/list/query"
ARTICLE_URL = "https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query"
CATALOG_ID = 49  # Latest Binance News; corporate-action notices are published here.

KEYWORDS = (
    "bstock", "dividend", "split", "distribution", "corporate action",
    "tradfi perpetual", "equity perpetual", "special funding",
)

TRACKED_BASES = [
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "QQQ", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA",
    "SPY", "EWY", "EWT", "ARTY", "MUU", "SNXX",
]


def _get_json(url: str, params: dict) -> dict:
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "000000":
        raise RuntimeError(f"Binance CMS error {payload.get('code')}: {payload.get('message')}")
    return payload.get("data") or {}


def extract_rich_text(body: str | dict | list) -> str:
    """Extract visible text from Binance CMS rich-text JSON."""
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except Exception:
            return html.unescape(re.sub(r"<[^>]+>", " ", body))
    parts = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("node") == "text" and node.get("text"):
                parts.append(str(node["text"]))
            for child in node.get("child") or []:
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(body)
    return html.unescape(" ".join(parts)).replace("&nbsp;", " ")


def relevant_title(title: str) -> bool:
    lowered = title.lower()
    return any(keyword in lowered for keyword in KEYWORDS)


def tracked_symbols(text: str) -> list[str]:
    upper = text.upper()
    out = []
    for base in TRACKED_BASES:
        if re.search(rf"\b{re.escape(base)}(?:B?USDT|B)?\b", upper):
            out.append(base)
    return sorted(set(out))


def fetch_article_versions(pages: int = 3, page_size: int = 50) -> list[dict]:
    candidates = {}
    for page in range(1, int(pages) + 1):
        data = _get_json(CATALOG_URL, {
            "catalogId": CATALOG_ID, "pageNo": page, "pageSize": page_size,
        })
        articles = data.get("articles") or []
        for article in articles:
            title = article.get("title") or ""
            if relevant_title(title) and article.get("code"):
                candidates[article["code"]] = article
        if not articles:
            break
        time.sleep(0.05)
    rows = []
    for code, article in sorted(candidates.items()):
        try:
            detail = _get_json(ARTICLE_URL, {"articleCode": code})
        except Exception as exc:
            rows.append({"code": code, "title": article.get("title"), "detail_error": str(exc)[:200]})
            continue
        text = extract_rich_text(detail.get("body") or "")
        searchable = f"{detail.get('title') or ''} {text}"
        content = json.dumps({
            "title": detail.get("title"), "publishDate": detail.get("publishDate"), "text": text,
        }, sort_keys=True)
        rows.append({
            "code": code,
            "id": detail.get("id"),
            "title": detail.get("title"),
            "publish_ts": detail.get("publishDate"),
            "published_at": (
                datetime.fromtimestamp(float(detail["publishDate"]) / 1000.0, tz=timezone.utc).isoformat()
                if detail.get("publishDate") else None
            ),
            "symbols": tracked_symbols(searchable),
            "text": text[:8000],
            "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        })
        time.sleep(0.05)
    return rows


def append_new_versions(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                seen.add((rec.get("code"), rec.get("content_sha256")))
            except json.JSONDecodeError:
                continue
    written = 0
    ts = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            key = (row.get("code"), row.get("content_sha256"))
            if key in seen:
                continue
            rec = dict(row)
            rec["observed_ts"] = ts
            rec["source"] = "binance_public_cms_catalog49"
            rec["caveat"] = "best-effort announcement surveillance; absence of a row is not proof of no corporate action"
            fh.write(json.dumps(rec) + "\n")
            seen.add(key)
            written += 1
    return written


def refresh_special_dividend_events(source_path: Path, out_path: Path) -> int:
    rows = []
    if source_path.exists():
        rows = [json.loads(line) for line in source_path.read_text().splitlines() if line.strip()]
    events = parse_special_dividend_notices(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in events))
    tmp.replace(out_path)
    return len(events)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/binance_corporate_actions_forward.jsonl")
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument("--interval-secs", type=float, default=900.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--special-out", default="artifacts/binance_special_dividend_events.jsonl")
    args = ap.parse_args()
    out = Path(args.out)
    while True:
        started = time.time()
        try:
            rows = fetch_article_versions(pages=args.pages)
            written = append_new_versions(out, rows)
            special_events = refresh_special_dividend_events(out, Path(args.special_out))
            print(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(), "articles": len(rows),
                "new_versions": written, "special_dividend_events": special_events,
            }), flush=True)
        except Exception as exc:  # noqa: BLE001 - surveillance must survive transient CMS failures
            print(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(), "error": str(exc),
            }), flush=True)
        if args.once:
            break
        time.sleep(max(5.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
