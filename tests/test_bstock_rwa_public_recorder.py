import json
import sys
sys.path.insert(0, '/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.bstock_rwa_public_recorder import compact_asset

def test_compact_asset():
    row={"ticker":"MUU","symbol":"MUUB","contractAddress":"0xabc","multiplier":"1.1","cs":"MUUBUSDT","lastUpdateTime":1}
    assert compact_asset(row)=={"ticker":"MUU","symbol":"MUUB","contract":"0xabc","multiplier":1.1,"spot_symbol":"MUUBUSDT","last_update_ms":1}


def test_collect_snapshot_includes_market_status(monkeypatch):
    import scripts.bstock_rwa_public_recorder as mod

    asset={"chainId":"56","ticker":"MUU","symbol":"MUUB","contractAddress":"0xabc","multiplier":"1"}
    monkeypatch.setattr(mod, "fetch_bstock_list", lambda session, timeout: [asset])
    monkeypatch.setattr(mod, "fetch_market_status", lambda session, timeout: {"marketStatus":"overnight","openState":True})
    monkeypatch.setattr(mod, "fetch_dynamic", lambda session, asset, timeout: {"ticker":"MUU","contract":"0xabc"})
    row=mod.collect_snapshot(["MUU"], 1.0)
    assert row["market_status"]["marketStatus"] == "overnight"
    assert row["dynamic"]["MUU"]["contract"] == "0xabc"


def test_collect_snapshot_can_omit_full_asset_list(monkeypatch):
    import scripts.bstock_rwa_public_recorder as mod

    asset={"chainId":"56","ticker":"MUU","symbol":"MUUB","contractAddress":"0xabc","multiplier":"1"}
    monkeypatch.setattr(mod, "fetch_bstock_list", lambda session, timeout: [asset])
    monkeypatch.setattr(mod, "fetch_market_status", lambda session, timeout: {})
    monkeypatch.setattr(mod, "fetch_dynamic", lambda session, asset, timeout: {"ticker":"MUU"})
    row=mod.collect_snapshot(["MUU"], 1.0, include_assets=False)
    assert row["assets"]==[]
    assert row["dynamic"]["MUU"]["ticker"]=="MUU"
