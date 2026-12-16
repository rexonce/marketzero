import json
from scripts.fetch_bstock_rwa_klines import candle_row, fetch_klines, load_contracts


def test_candle_row_marks_raw_token_units():
    row=candle_row('muu','0xabc','1m',[60000,'10','11','9','10.5','3',119999])
    assert row['symbol']=='MUU'
    assert row['open']==10.0
    assert 'divide by the contemporaneous shares multiplier' in row['unit_note']


def test_fetch_klines_paginates_forward(monkeypatch):
    import scripts.fetch_bstock_rwa_klines as mod
    pages={
        0:[[0,'1','1','1','1','0',59999],[60000,'2','2','2','2','0',119999]],
        120000:[[120000,'3','3','3','3','0',179999]],
    }
    monkeypatch.setattr(mod,'fetch_page',lambda session,contract,interval,start,limit,timeout:pages.get(start,[]))
    rows=fetch_klines('MUU','0xabc','1m',0,180000,limit=2)
    assert [r['open_time_ms'] for r in rows]==[0,60000,120000]


def test_load_contracts_uses_latest_rwa_snapshot(tmp_path):
    path=tmp_path/'rwa.jsonl'
    path.write_text(json.dumps({'assets':[{'ticker':'OLD','contract':'0xold'}]})+'\n'+json.dumps({'assets':[{'ticker':'MUU','contract':'0xabc'}]})+'\n')
    assert load_contracts(path)=={'MUU':'0xabc'}
