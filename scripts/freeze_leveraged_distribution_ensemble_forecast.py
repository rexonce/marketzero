"""Freeze an equal-weight trailing/structural distribution amount ensemble."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def parse_utc_ms(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def publication_end_ms(value: str | None) -> int | None:
    """Conservative UTC availability time for a filing date or timestamp."""
    if not value:
        return None
    text = str(value)
    try:
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            dt = datetime.fromisoformat(text).replace(tzinfo=timezone.utc) + timedelta(days=1) - timedelta(milliseconds=1)
        else:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def latest_rows(path: Path, freeze_type: str, freeze_ms: int | None = None) -> dict:
    rows = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("freeze_type") != freeze_type:
                continue
            row_ms = parse_utc_ms(row.get("freeze_utc"))
            if freeze_ms is not None and (row_ms is None or row_ms > int(freeze_ms)):
                continue
            if freeze_ms is not None and any(
                (publication_ms := publication_end_ms(row.get(field))) is not None and publication_ms > int(freeze_ms)
                for field in ("source_filed_date", "nport_filed_date")
            ):
                continue
            key = (row.get("symbol"), row.get("ex_date"))
            prior = rows.get(key)
            if prior is None or (row_ms or 0) >= (parse_utc_ms(prior.get("freeze_utc")) or 0):
                rows[key] = row
    return rows


def ensemble_rows(
    trailing: dict,
    structural: dict,
    freeze_ms: int,
    overrides: dict | None = None,
    trailing_weight: float = 0.5,
    audited_income: dict | None = None,
    audited_weight: float = 0.5,
) -> list[dict]:
    out = []
    audited_income = audited_income or {}
    for key in sorted(set(trailing) | set(structural) | set(audited_income)):
        trail = trailing.get(key)
        struct = structural.get(key)
        audit = audited_income.get(key)
        symbol, ex_date = key
        trail_has_evidence = trail is not None and trail.get("confidence") != "no_evidence"
        if audit is not None and audit.get("model") == "audited_ncsrs_net_investment_income_runrate_v1":
            raise ValueError("unit-invalid audited income rows must not be used")
        if trail_has_evidence and audit:
            weight = float(audited_weight)
            if not 0.0 < weight < 1.0:
                raise ValueError("audited_weight must be strictly between 0 and 1 when both evidence sources exist")
            point = weight * float(audit["audited_income_distribution_yield_bp"]) + (1.0 - weight) * float(trail["forecast_distribution_yield_bp"])
            mode = f"audited_income_{weight:.2f}_trailing_{1.0 - weight:.2f}_v3"
            confidence = "medium_low"
        elif audit:
            point = float(audit["audited_income_distribution_yield_bp"])
            mode = "audited_income_only_trailing_no_evidence_v3"
            confidence = "low"
        elif trail_has_evidence and struct:
            weight = float(trailing_weight)
            if not 0.0 < weight < 1.0:
                raise ValueError("trailing_weight must be strictly between 0 and 1 when both evidence sources exist")
            point = weight * float(trail["forecast_distribution_yield_bp"]) + (1.0 - weight) * float(struct["structural_distribution_yield_bp"])
            mode = "equal_weight_structural_trailing" if weight == 0.5 else f"weighted_{weight:.2f}_trailing_structural"
            confidence = "medium_low"
        elif trail_has_evidence:
            point = float(trail["forecast_distribution_yield_bp"])
            mode = "trailing_only_structural_unavailable"
            confidence = trail.get("confidence", "low")
        elif struct:
            point = float(struct["structural_distribution_yield_bp"])
            mode = "structural_only_trailing_no_evidence"
            confidence = "very_low"
        else:
            point = float(trail["forecast_distribution_yield_bp"])
            mode = "trailing_only_no_evidence"
            confidence = "no_evidence"
        override = (overrides or {}).get(key)
        if override is not None:
            if override.get("ensemble_distribution_yield_override_bp") is None:
                raise ValueError(f"audited override missing ensemble_distribution_yield_override_bp for {key}")
            point = float(override["ensemble_distribution_yield_override_bp"])
            mode += "_audited_negative_control"
            confidence = "negative_control"
        row = {
            "research_only": True,
            "live_trading_authorized": False,
            "freeze_type": "leveraged_distribution_ensemble_forecast",
            "freeze_utc": iso_ms(freeze_ms),
            "model": "audited_income_trailing_weighted_v3" if audit else ("nport_trailing_equal_weight_v1" if float(trailing_weight) == 0.5 else "nport_trailing_weighted_v2"),
            "symbol": symbol,
            "ex_date": ex_date,
            "ensemble_distribution_yield_bp": point,
            "net_70pct_ensemble_yield_bp": point * 0.70,
            "forecast_distribution_yield_bp": point,
            "net_70pct_forecast_yield_bp": point * 0.70,
            "ensemble_mode": mode,
            "confidence": confidence,
        }
        if override is not None:
            row["audited_tax_override"] = {
                key_: override.get(key_) for key_ in sorted(override)
                if key_ not in {"freeze_type", "freeze_utc", "symbol", "ex_date"}
            }
        if trail:
            row["trailing_distribution_yield_bp"] = trail.get("forecast_distribution_yield_bp")
            row["trailing_event_key"] = trail.get("event_key")
        if struct:
            row["structural_distribution_yield_bp"] = struct.get("structural_distribution_yield_bp")
            row["structural_event_key"] = struct.get("event_key")
            row["nport_accession"] = struct.get("nport_accession")
            row["nport_period_end"] = struct.get("nport_period_end")
            row["nport_filed_date"] = struct.get("nport_filed_date")
        if audit:
            row["audited_income_distribution_yield_bp"] = audit.get("audited_income_distribution_yield_bp")
            row["audited_net_investment_income_annual_pct"] = audit.get("audited_net_investment_income_annual_pct")
            row["audited_income_source_accession"] = audit.get("source_accession")
            row["audited_income_source_period_end"] = audit.get("source_period_end")
            row["audited_income_source_filed_date"] = audit.get("source_filed_date")
        out.append(row)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trailing-path", type=Path, required=True)
    parser.add_argument("--structural-path", type=Path, required=True)
    parser.add_argument("--override-path", type=Path, default=None)
    parser.add_argument("--audited-income-path", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze-ms", type=int, default=None)
    parser.add_argument("--trailing-weight", type=float, default=0.5)
    parser.add_argument("--audited-weight", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    freeze_ms = int(args.freeze_ms) if args.freeze_ms is not None else int(time.time() * 1000)
    if args.override_path and not args.override_path.exists():
        raise FileNotFoundError(f"override path does not exist: {args.override_path}")
    if args.audited_income_path and not args.audited_income_path.exists():
        raise FileNotFoundError(f"audited income path does not exist: {args.audited_income_path}")
    rows = ensemble_rows(
        latest_rows(args.trailing_path, "leveraged_distribution_amount_forecast", freeze_ms),
        latest_rows(args.structural_path, "leveraged_distribution_structural_forecast", freeze_ms),
        freeze_ms,
        latest_rows(args.override_path, "leveraged_distribution_audited_tax_override", freeze_ms) if args.override_path else {},
        args.trailing_weight,
        latest_rows(args.audited_income_path, "leveraged_distribution_audited_income_forecast", freeze_ms) if args.audited_income_path else {},
        args.audited_weight,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"written": len(rows), "out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
