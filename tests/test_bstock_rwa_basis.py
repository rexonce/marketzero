import json
from scripts.analyze_bstock_rwa_basis import analyze_symbol, latest_at_or_before, load_rwa_rows


def test_latest_at_or_before_enforces_age():
    rows=[{"ts_ms":1000,"mid":10},{"ts_ms":5000,"mid":11}]
    times=[r["ts_ms"] for r in rows]
    assert latest_at_or_before(rows,times,6000,1500)["mid"]==11
    assert latest_at_or_before(rows,times,6000,500) is None


def test_analyze_symbol_computes_basis_and_forward_change():
    rwa=[{"ts_ms":0,"reference_price":100.0},{"ts_ms":300000,"reference_price":100.0}]
    spot=[{"ts_ms":0,"mid":101.0,"bid":100.9,"ask":101.1,"spread_bps":1.0},{"ts_ms":300000,"mid":100.0,"bid":99.9,"ask":100.1,"spread_bps":1.0}]
    out=analyze_symbol(rwa,spot,[300])
    assert out["observations"]==2
    assert abs(out["basis_bp"]["median"]-50.0)<1e-9
    assert out["fwd_basis_change_300s_bp"]["n"]==1
    assert abs(out["fwd_basis_change_300s_bp"]["mean"]+100.0)<1e-9


def test_load_rwa_rows_extracts_dynamic(tmp_path):
    path=tmp_path/'rwa.jsonl'
    path.write_text(json.dumps({"event_type":"bstock_rwa_public_snapshot","captured_ms":1,"market_status":{"marketStatus":"overnight"},"dynamic":{"MUU":{"reference_price":10.0,"token_price":10.1,"shares_multiplier":1.01,"reason_code":"TRADING"}}})+'\n')
    rows=load_rwa_rows(path,{"MUU"})["MUU"]
    assert rows[0]["reference_price"]==10.0
    assert rows[0]["market_status"]=="overnight"


def test_file_hour_ms_reads_compressed_and_plain_names():
    from pathlib import Path
    from scripts.analyze_bstock_rwa_basis import file_hour_ms
    assert file_hour_ms(Path('binance_spot_execution_stream_20261216_08.jsonl')) == file_hour_ms(Path('binance_spot_execution_stream_20261216_08.jsonl.gz'))
    assert file_hour_ms(Path('other.jsonl')) is None


def test_load_spot_rows_computes_mid_from_bid_ask(tmp_path):
    import json
    from scripts.analyze_bstock_rwa_basis import load_spot_rows

    path=tmp_path/'binance_spot_execution_stream_20261216_08.jsonl'
    path.write_text(json.dumps({"type":"spot_book_ticker","recv_ms":1000,"symbols":{"MUU":{"bid":10.0,"ask":10.2}}})+'\n')
    rows=load_spot_rows(tmp_path,{"MUU"})["MUU"]
    assert rows[0]["mid"]==10.1
    assert abs(rows[0]["spread_bps"]-200.0)<1e-9


def test_analyzer_counts_zero_token_volume_rows(tmp_path):
    import json
    from scripts.analyze_bstock_rwa_basis import analyze_basis
    rwa=tmp_path/'rwa.jsonl'
    rwa.write_text(json.dumps({'event_type':'bstock_rwa_public_snapshot','captured_ms':1000,'dynamic':{'MUU':{'reference_price':10.0,'token_volume24h':0.0}}})+'\n')
    spot=tmp_path/'spot';spot.mkdir()
    (spot/'binance_spot_execution_stream_20200101_00.jsonl').write_text(json.dumps({'type':'spot_book_ticker','recv_ms':1000,'symbols':{'MUU':{'bid':9.9,'ask':10.1}}})+'\n')
    out=analyze_basis(rwa,spot,{'MUU'},[300])['symbols']['MUU']
    assert out['zero_token_volume_observations']==1
