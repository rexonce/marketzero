import json
from scripts.fetch_bstock_rwa_klines import candle_row, fetch_klines, load_contracts, parse_ms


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


def test_parse_ms_treats_naive_input_as_utc():
    assert parse_ms("2026-12-15T00:55:00") == parse_ms("2026-12-15T00:55:00Z")


def test_fetch_klines_continues_after_sparse_short_page(monkeypatch):
    import scripts.fetch_bstock_rwa_klines as mod

    pages={
        0:[[0,'1','1','1','1','0',59999]],
        60000:[[60000,'2','2','2','2','0',119999]],
        120000:[[120000,'3','3','3','3','0',179999]],
    }
    monkeypatch.setattr(mod,'fetch_page',lambda session,contract,interval,start,limit,timeout:pages.get(start,[]))
    rows=fetch_klines('MUU','0xabc','1m',0,180000,limit=2)
    assert [r['open_time_ms'] for r in rows]==[0,60000,120000]


def test_fetch_klines_excludes_candle_open_at_cutoff_but_unclosed(monkeypatch):
    import scripts.fetch_bstock_rwa_klines as mod

    monkeypatch.setattr(mod,'fetch_page',lambda session,contract,interval,start,limit,timeout:[[0,'1','1','1','1','0',59999],[60000,'2','2','2','2','0',119999]])
    rows=fetch_klines('MUU','0xabc','1m',0,90000,limit=2)
    assert [r['open_time_ms'] for r in rows]==[0]


def test_load_contracts_reads_compact_dynamic_rows(tmp_path):
    path=tmp_path/'compact.jsonl'
    path.write_text(json.dumps({'assets':[],'dynamic':{'MUU':{'ticker':'MUU','contract':'0xabc'}}})+'\n')
    assert load_contracts(path)=={'MUU':'0xabc'}


def test_load_contracts_unions_full_and_compact_snapshot_rows(tmp_path):
    path=tmp_path/'mixed.jsonl'
    rows=[
        {'assets':[{'ticker':'MUU','contract':'0xmuu'},{'ticker':'AVGO','contract':'0xavgo'}],'dynamic':{}},
        {'assets':[],'dynamic':{'MUU':{'ticker':'MUU','contract':'0xmuu-new'}}},
    ]
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    assert load_contracts(path)=={'MUU':'0xmuu-new','AVGO':'0xavgo'}


def test_load_contracts_does_not_resurrect_unlisted_symbol(tmp_path):
    path=tmp_path/'mixed.jsonl'
    rows=[
        {'assets':[{'ticker':'MUU','contract':'0xmuu'}],'dynamic':{}},
        {'assets':[],'dynamic':{'MUU':{'ticker':'MUU','contract':'0xmuu-new'}}},
        {'assets':[{'ticker':'AVGO','contract':'0xavgo'}],'dynamic':{}},
    ]
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    assert load_contracts(path)=={'AVGO':'0xavgo'}
