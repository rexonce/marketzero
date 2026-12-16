from scripts.external_bstock_venue_recorder import parse_levels


def test_parse_levels_numeric():
    assert parse_levels([["14.02", "3.5"]]) == [[14.02, 3.5]]


def test_snapshot_timestamp_follows_response(monkeypatch):
    import scripts.external_bstock_venue_recorder as recorder

    calls = iter(["2026-01-01T00:00:00+00:00", "2026-01-01T00:00:02+00:00"])
    monkeypatch.setattr(recorder, "utc_now", lambda: next(calls))
    monkeypatch.setattr(recorder, "fetch_lbank", lambda session, symbol, timeout_secs: {"mid": 1.0})
    monkeypatch.setattr(recorder, "fetch_coingecko", lambda session, symbol, timeout_secs: {"ticker_count": 0})
    monkeypatch.setattr(recorder, "fetch_hotcoin", lambda session, symbol, timeout_secs: {"mid": 1.0})
    row = recorder.snapshot(None, ["MUUB"], 1.0)
    assert row["request_started_utc"] == "2026-01-01T00:00:00+00:00"
    assert row["captured_utc"] == "2026-01-01T00:00:02+00:00"



def test_coingecko_parse(monkeypatch):
    import scripts.external_bstock_venue_recorder as recorder

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"tickers": [{"market": {"identifier": "kcex"}, "last": 14.0, "bid_ask_spread_percentage": 0.1}]}

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    row = recorder.fetch_coingecko(Session(), "MUUB", 1.0)
    assert row["venues"]["kcex"]["bid_ask_spread_bp"] == 10.0



def test_hotcoin_status_parse(monkeypatch):
    import scripts.external_bstock_venue_recorder as recorder

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": {"lastUpdate": 123, "list": [{"coinId": 2594, "coin": "MUUB", "assetType": "Token", "deposits": "Offline", "withdrawals": "Offline", "trading": "Active"}]}}

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    row = recorder.fetch_hotcoin_status(Session(), ["MUUB"], 1.0)
    assert row["last_update_ms"] == 123
    assert row["rows"]["MUUB"]["deposits"] == "Offline"
    assert row["rows"]["MUUB"]["trading"] == "Active"


def test_ourbit_status_parse():
    import scripts.external_bstock_venue_recorder as recorder

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"currency": "MUUB", "displayAlias": "MUUB", "depositState": 2, "withdrawState": 2, "chains": [{"enableDeposit": False, "enableWithdraw": False}]}]}

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    row = recorder.fetch_ourbit_status(Session(), ["MUUB"], 1.0)
    assert row["rows"]["MUUB"]["deposit_state"] == 2
    assert row["rows"]["MUUB"]["chains"][0]["enableDeposit"] is False


def test_hotcoin_parse(monkeypatch):
    import scripts.external_bstock_venue_recorder as recorder

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ticker": [{"ticker": [{"last": "14", "vol": "2", "amount": "28", "buy": "13.9", "sell": "14.1", "ts": 1}]}]}

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    row = recorder.fetch_hotcoin(Session(), "MUUB", 1.0)
    assert row["mid"] == 14.0
    assert row["volume24h_base"] == 2.0
