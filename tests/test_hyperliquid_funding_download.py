from scripts.download_hyperliquid_funding_history import fetch_funding_history


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_funding_history_paginates_and_deduplicates(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append(json)
        start = json["startTime"]
        if start == 0:
            rows = [{"coin": "xyz:AVGO", "time": i, "fundingRate": "0.1", "premium": "0.2"} for i in range(500)]
        elif start == 500:
            rows = [{"coin": "xyz:AVGO", "time": 499, "fundingRate": "0.1", "premium": "0.2"}]
        else:
            rows = []
        return FakeResponse(rows)

    monkeypatch.setattr("scripts.download_hyperliquid_funding_history.requests.post", fake_post)
    rows = fetch_funding_history("xyz:AVGO", 0, 1000, max_rows=500)
    assert len(rows) == 500
    assert rows[0]["time_ms"] == 0
    assert rows[-1]["time_ms"] == 499
    assert calls[1]["startTime"] == 500
