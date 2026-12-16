import json

from scripts import capture_adgm_bstock_disclosures as adgm


def test_parse_adjustment_time_assumes_gst_plus4():
    assert adgm.parse_adjustment_time("23 Sep 2026, 09:01 GST") == "2026-09-23T05:01:00+00:00"
    assert adgm.parse_adjustment_time("bad") is None


def test_parse_corporate_action_pdf_extracts_distribution_fields(monkeypatch):
    sample = """
    Field Detail
    Affected Certificate (Ticker) ProShares UltraPro Short QQQ bStocks (SQQQB)
    ISIN AE000A4AWH81
    Underlying ETF ProShares UltraPro Short QQQ (NASDAQ: SQQQ)
    Ex-Dividend Date (Underlying ETF) 23 Sep 2026
    Dividend per Underlying ETF US$0.47
    Multiplier (Pre-Adjustment) 1
    Multiplier (Post-Adjustment) 1.009841
    Certificates Outstanding (Pre-Adjustment) 19428.887757
    Certificates Outstanding (Post-Adjustment) 19620.087757
    Adjustment Date & Time 23 Sep 2026, 09:01 GST
    """
    monkeypatch.setattr(adgm, "pdf_text", lambda content: sample)
    row = adgm.parse_corporate_action_pdf(b"pdf", {"certificate_ticker": "SQQQB"}, "2026-12-16T00:00:00+00:00")
    assert row["corporate_action_type"] == "cash_distribution_reinvestment"
    assert row["underlying_symbol"] == "SQQQ"
    assert row["dividend_per_underlying_usd_disclosed"] == 0.47
    assert row["multiplier_post_adjustment"] == 1.009841
    assert row["adjustment_time_utc_assuming_gst_plus4"] == "2026-09-23T05:01:00+00:00"


def test_parse_corporate_action_pdf_extracts_underlying_shares_and_split(monkeypatch):
    sample = """
    Affected Certificate (Ticker) Tradr 2X Long SNDK ETF bStocks (SNXXB)
    ISIN AE000A4AV1N8
    Split Effective Date / Ex-Date 8 Dec 2026
    Split Ratio 1 for 8 Reverse Split
    Multiplier (Pre-Adjustment) 1
    Multiplier (Post-Adjustment) 0.125
    Adjustment Date & Time 8 Dec 2026, 13:23 GST
    """
    monkeypatch.setattr(adgm, "pdf_text", lambda content: sample)
    row = adgm.parse_corporate_action_pdf(b"pdf", {"certificate_ticker": "SNXXB"}, "now")
    assert row["corporate_action_type"] == "stock_split_multiplier_adjustment"
    assert row["underlying_symbol"] == "SNXX"
    assert row["multiplier_post_adjustment"] == 0.125


def test_append_new_rows_deduplicates_document_hash(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = {"document_sha256": "abc", "x": 1}
    assert adgm.append_new_rows(path, [row]) == 1
    assert adgm.append_new_rows(path, [row.copy(), {**row, "x": 2}]) == 0
    assert len(json.loads(path.read_text().strip())) == 1 or len(path.read_text().strip().splitlines()) == 1
