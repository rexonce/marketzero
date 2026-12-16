from scripts.scan_bstock_activation_seams import parse_notice


def test_muu_delayed_activation_high_severity():
    row = {
        "id": 1,
        "title": "Binance Will Support the Capital Gains Distribution of Direxion Daily MU Bull 2X Shares (MUU) via bStocks",
        "published_at": "2026-12-13T22:00:00+00:00",
        "symbols": ["MUU"],
        "text": """
        Users with MUUB holdings in their Binance accounts at the snapshot at 2026-12-10 01:00 (UTC) will be eligible.
        For on-chain holders of MUUB, the distribution will be applied through a multiplier adjustment at 2026-12-17 01:00 (UTC).
        The token conversion service for 1:1 swaps between MUU/MUUB will not be affected.
        At 2026-12-17 00:00 (UTC), deposits and withdrawals of MUUB will be suspended.
        """,
    }
    out = parse_notice(row)
    assert out["severity"] == "high"
    assert out["seam_flag"] is True
    assert out["activation_minus_snapshot_hours"] == 168.0
    assert out["published_minus_snapshot_hours"] == 93.0
    assert out["announced_after_snapshot"] is True
    assert out["withdrawal_open_after_snapshot_hours"] == 167.0
    assert out["conversion_open_after_snapshot"] is True


def test_ewy_same_time_suspension_no_seam():
    row = {
        "id": 2,
        "title": "Binance Will Support the Capital Gains Distribution of iShares MSCI South Korea ETF (EWY) via bStocks",
        "symbols": ["EWY"],
        "text": """
        Users with EWYB holdings on the record date snapshot at 2026-12-15 01:00 (UTC) will be eligible.
        At 2026-12-15 00:00 (UTC), the token conversion service for 1:1 swaps between EWY/EWYB will be suspended.
        At 2026-12-15 00:00 (UTC), deposits and withdrawals of EWYB will be suspended.
        """,
    }
    out = parse_notice(row)
    assert out["severity"] == "none"
    assert out["seam_flag"] is False


def test_consecutive_bullets_do_not_steal_activation_time():
    row = {
        "id": 3,
        "title": "MUUB bStocks",
        "text": (
            "For on-chain holders of MUUB, the distribution will be applied through a multiplier adjustment at 2026-12-17 01:00 (UTC) "
            "At 2026-12-17 00:00 (UTC), deposits and withdrawals of MUUB will be suspended "
            "Deposits and withdrawals of MUUB will resume when the distribution is completed."
        ),
    }
    out = parse_notice(row)
    assert out["withdrawal_suspension_utc"] == "2026-12-17T00:00:00+00:00"


def test_conversion_only_delayed_activation_is_medium_seam():
    row = {
        "id": 4,
        "title": "TESTB bStocks",
        "text": (
            "Users with TESTB holdings at the snapshot at 2026-12-10 01:00 (UTC) will be eligible. "
            "For on-chain holders, the distribution will be applied through a multiplier adjustment at 2026-12-17 01:00 (UTC). "
            "The token conversion service for 1:1 swaps will not be affected. "
            "At 2026-12-10 02:00 (UTC), deposits and withdrawals of TESTB will be suspended."
        ),
    }
    out = parse_notice(row)
    assert out["seam_flag"] is True
    assert out["severity"] == "medium"


def test_underlying_symbols_are_not_added():
    row = {"id": 5, "title": "MUU distribution via bStocks", "symbols": ["MU", "MUU"], "text": "MUUB holders"}
    assert parse_notice(row)["symbols"] == ["MUU"]


def test_null_title_does_not_abort_scan_rows():
    from scripts.scan_bstock_activation_seams import scan_rows

    assert scan_rows([{"id": 6, "title": None, "text": "bStocks notice"}])
