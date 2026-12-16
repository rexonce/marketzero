from scripts.analyze_bstock_reconciliation_history import (
    burn_time_pattern,
    fetch_binplorer_operations,
    parse_unix_utc,
    daily_totals,
    net_address_flows,
    summarize_operations,
)

ZERO = "0x" + "0" * 40
HOT = "0x52854a35cf896a57b3a861ba7fbd2171f2445ef2"
MINTING = "0x5948602680fe4aea08d98302337a2715b3aadad1"
REDEMPTION = "0xc94e485510c458860f89d23dcb8dd34bd10e6b8b"


def op(ts, typ, frm, to, amount):
    return {
        "timestamp": ts,
        "utc": "2026-12-15T23:27:44+00:00",
        "type": typ,
        "transaction_hash": "0xabc",
        "priority": 1,
        "from": frm,
        "to": to,
        "amount_raw_units": amount,
    }


def test_daily_totals_separate_mint_burn_and_transfer_count():
    rows = [
        op(1797430000, "mint", ZERO, MINTING, 100.0),
        op(1797430001, "burn", REDEMPTION, ZERO, 40.0),
        op(1797430002, "transfer", MINTING, HOT, 100.0),
    ]
    row = daily_totals(rows)[0]
    assert row["minted_raw_units"] == 100.0
    assert row["burned_raw_units"] == 40.0
    assert row["net_supply_change_raw_units"] == 60.0
    assert row["transfer_count"] == 1


def test_net_address_flows_track_inventory_center():
    rows = [
        op(1797430000, "mint", ZERO, MINTING, 100.0),
        op(1797430001, "transfer", MINTING, HOT, 100.0),
        op(1797430002, "transfer", HOT, REDEMPTION, 40.0),
        op(1797430003, "burn", REDEMPTION, ZERO, 40.0),
    ]
    flows = net_address_flows(rows)
    assert flows[HOT]["net"] == 60.0
    assert flows[MINTING]["net"] == 0.0
    assert flows[REDEMPTION]["net"] == 0.0
    assert flows[ZERO]["net"] == -60.0


def test_summary_marks_recurring_operational_burn_pattern():
    rows = [
        op(1795920000, "burn", REDEMPTION, ZERO, 10.0),
        op(1796000000, "burn", REDEMPTION, ZERO, 20.0),
        op(1796000001, "mint", ZERO, MINTING, 50.0),
    ]
    row = summarize_operations("MUU", "0x0bb3", 1795900000, rows, HOT, "2026-12-16T00:00:00Z")
    assert row["burn_count"] == 2
    assert row["burn_to_mint_ratio"] == 0.6
    assert len(burn_time_pattern(rows)) == 2



def test_binplorer_pagination_reuses_oldest_timestamp_for_same_second_events(monkeypatch):
    urls = []

    class Response:
        def __init__(self, rows):
            self.rows = rows

        def raise_for_status(self):
            return None

        def json(self):
            return {"operations": self.rows}

    def fake_get(url, **kwargs):
        urls.append(url)
        if len(urls) == 1:
            return Response([{
                "timestamp": 100,
                "transactionHash": "0x1",
                "type": "transfer",
                "value": "1000000000000000000",
                "priority": 1,
                "from": "0x" + "1" * 40,
                "to": "0x" + "2" * 40,
            }])
        return Response([])

    monkeypatch.setattr("scripts.analyze_bstock_reconciliation_history.requests.get", fake_get)
    fetch_binplorer_operations("0xabc", 1, max_pages=2, sleep_secs=0)
    assert "timestamp=100" in urls[1]



def test_binplorer_max_pages_marks_history_partial(monkeypatch):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"operations": [{
                "timestamp": 100,
                "transactionHash": "0x1",
                "type": "mint",
                "value": "1000000000000000000",
                "priority": 1,
                "from": "0x" + "0" * 40,
                "to": "0x" + "2" * 40,
            }]}

    monkeypatch.setattr("scripts.analyze_bstock_reconciliation_history.requests.get", lambda *args, **kwargs: Response())
    _, meta = fetch_binplorer_operations("0xabc", 50, max_pages=1, sleep_secs=0)
    assert meta["history_complete_to_start"] is False
    assert meta["partial_history_reason"] == "max_pages reached before crossing start_unix"



def test_naive_start_utc_is_interpreted_as_utc():
    assert parse_unix_utc("2026-12-10T01:00:00") == parse_unix_utc("2026-12-10T01:00:00Z")
