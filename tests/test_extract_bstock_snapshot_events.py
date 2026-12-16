from scripts.extract_bstock_snapshot_events import extract_snapshot_events


def test_extract_multiple_symbols_and_snapshot():
    text = "Eligibility: Users with GLWB and LLYB holdings on the record date snapshot at  2026-11-13 01:00 (UTC)  will be eligible."
    rows = extract_snapshot_events(text)
    assert [row["symbol"] for row in rows] == ["GLWB", "LLYB"]
    assert rows[0]["snapshot_utc"] == "2026-11-13T01:00:00Z"


def test_extract_comma_separated_symbols():
    text = "Users with WENB, NVDAB, and QCOMB holdings on the record date snapshot at 2026-12-01 01:00 (UTC) will be eligible."
    rows = extract_snapshot_events(text)
    assert [row["symbol"] for row in rows] == ["WENB", "NVDAB", "QCOMB"]


def test_does_not_cross_sentence_into_snapshot_eligibility():
    text = "Users with AAAAB holdings may trade normally. Users with BBBBB holdings on the record date snapshot at 2026-12-01 01:00 (UTC) will be eligible."
    rows = extract_snapshot_events(text)
    assert [row["symbol"] for row in rows] == ["BBBBB"]


def test_read_announcements_preserves_versioned_history(tmp_path):
    from scripts.extract_bstock_snapshot_events import read_announcements
    path = tmp_path / "ann.jsonl"
    rows = [
        {"code": "x", "id": 1, "observed_ts": "2026-01-02T00:00:00+00:00", "text": "Users with AAAAB holdings on the record date snapshot at 2026-01-10 01:00 (UTC) will be eligible."},
        {"code": "x", "id": 1, "observed_ts": "2026-01-01T00:00:00+00:00", "text": "Users with AAAAB holdings on the record date snapshot at 2026-01-09 01:00 (UTC) will be eligible."},
    ]
    path.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows))
    events = read_announcements(path)
    assert len(events) == 2
    assert sorted(row["snapshot_utc"] for row in events) == ["2026-01-09T01:00:00Z", "2026-01-10T01:00:00Z"]
    latest = [row for row in events if row["snapshot_utc"] == "2026-01-10T01:00:00Z"][0]
    assert latest["announcement_version_is_latest"] is True


def test_decimal_holding_threshold_does_not_hide_snapshot():
    text = "Users with at least 0.1 NVDAB holdings on the record date snapshot at 2026-12-02 01:00 (UTC) will be eligible."
    rows = extract_snapshot_events(text)
    assert [row["symbol"] for row in rows] == ["NVDAB"]


def test_numeric_sentence_end_still_separates_sentences():
    text = "Users with AAAAB holdings may trade 100. Users with BBBBB holdings on the record date snapshot at 2026-12-01 01:00 (UTC) will be eligible."
    rows = extract_snapshot_events(text)
    assert [row["symbol"] for row in rows] == ["BBBBB"]
