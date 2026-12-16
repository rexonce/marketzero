from scripts.tradr_distribution_notice_recorder import parse_notice_rows


def test_parse_notice_rows_extracts_tbd_and_numeric_rows():
    text = (
        "As of 12/15/2026\n"
        "UNX Tradr 2X Long U Daily ETF 12/17/2026 12/17/2026 12/21/2026 $0.00 $13.74325 $0.00 Estimated\n"
        "SNXX Tradr 2X Long SNDK Daily ETF 12/28/2026 12/28/2026 12/31/2026 TBD TBD TBD Estimated\n"
    )
    rows = parse_notice_rows(text)
    assert len(rows) == 2
    assert rows[0]["symbol"] == "UNX"
    assert rows[0]["short_term_capital_gain"] == 13.74325
    assert rows[1]["symbol"] == "SNXX"
    assert rows[1]["short_term_capital_gain"] is None
    assert rows[1]["ex_date"] == "2026-12-28"
