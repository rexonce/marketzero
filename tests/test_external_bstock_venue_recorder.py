from scripts.external_bstock_venue_recorder import parse_levels


def test_parse_levels_numeric():
    assert parse_levels([["14.02", "3.5"]]) == [[14.02, 3.5]]


def test_snapshot_timestamp_follows_response(monkeypatch):
    import scripts.external_bstock_venue_recorder as recorder

    calls = iter(["2026-01-01T00:00:00+00:00", "2026-01-01T00:00:02+00:00"])
    monkeypatch.setattr(recorder, "utc_now", lambda: next(calls))
    monkeypatch.setattr(recorder, "fetch_lbank", lambda session, symbol, timeout_secs: {"mid": 1.0})
    row = recorder.snapshot(None, ["MUUB"], 1.0)
    assert row["request_started_utc"] == "2026-01-01T00:00:00+00:00"
    assert row["captured_utc"] == "2026-01-01T00:00:02+00:00"
