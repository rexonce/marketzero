import json
import sys
sys.path.insert(0, '/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.bstock_rwa_public_recorder import compact_asset

def test_compact_asset():
    row={"ticker":"MUU","symbol":"MUUB","contractAddress":"0xabc","multiplier":"1.1","cs":"MUUBUSDT","lastUpdateTime":1}
    assert compact_asset(row)=={"ticker":"MUU","symbol":"MUUB","contract":"0xabc","multiplier":1.1,"spot_symbol":"MUUBUSDT","last_update_ms":1}
