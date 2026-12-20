from scripts import capture_adgm_bstock_outstanding as outstanding


def test_parse_outstanding_pdf_extracts_target_rows(monkeypatch):
    sample = """
    Disclosure on Outstanding Certificates as of 11 Dec 2026
    List, as of 11 Dec 2026 23:59:59 UTC.
    23 Semicon Bull 3X ETF bStocks SOXLB AE000A4AVMJ8 1417839 1385412 5925000 23.93%
    40 Direxion MU Bull 2X ETF bStocks MUUB AE000A4AV1L2 408665 403571 8095000 5.05%
    """
    monkeypatch.setattr(outstanding, "pdf_text", lambda content: sample)
    rows = outstanding.parse_outstanding_pdf(b"pdf", {"published_at_raw": "now"}, "captured", {"SOXL", "MUU"})
    assert len(rows) == 2
    soxl = next(row for row in rows if row["underlying_symbol"] == "SOXL")
    assert soxl["total_certificates_outstanding"] == 1417839
    assert soxl["trading_within_rie_certificates"] == 1385412
    assert soxl["maximum_certificates_under_prospectus"] == 5925000
    assert soxl["percent_maximum_offered"] == 23.93


def test_append_new_rows_deduplicates_document_and_ticker(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = {"document_sha256": "abc", "certificate_ticker": "SQQQB"}
    other = {"document_sha256": "abc", "certificate_ticker": "TQQQB"}
    assert outstanding.append_new_rows(path, [row, other]) == 2
    assert outstanding.append_new_rows(path, [row.copy(), other.copy()]) == 0
