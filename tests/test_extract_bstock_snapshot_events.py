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
