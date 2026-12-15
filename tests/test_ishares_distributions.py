from scripts.download_ishares_distributions import extract_distributions, parse_product_links


def test_parse_product_links_extracts_ticker_product_path():
    page = '<a href="/us/products/239681/ishares-msci-south-korea-etf">EWY</a>'
    assert parse_product_links(page)["EWY"] == "/us/products/239681/ishares-msci-south-korea-etf"


def test_extract_distributions_decomposes_income_and_capital_gains():
    def point(key, values):
        vals = ",".join('"' + str(v) + '"' for v in values)
        return '"%s":{"name":"%s","formattedValue":[%s]}' % (key, key, vals)

    page = ",".join([
        point("recordDate", ["Dec 15, 2026"]),
        point("exDate", ["Dec 15, 2026"]),
        point("payableDate", ["Dec 18, 2026"]),
        point("totalDistribution", ["16.081677"]),
        point("incomeAmount", ["5.981802"]),
        point("shortTermCapitalGain", ["10.099875"]),
        point("longTermCapitalGain", ["0.000000"]),
    ])
    rows = extract_distributions("EWY", "/us/products/239681/x", page)
    assert rows == [{
        "symbol": "EWY",
        "product_url": "https://www.ishares.com/us/products/239681/x",
        "record_date": "2026-12-15",
        "ex_date": "2026-12-15",
        "payable_date": "2026-12-18",
        "total_distribution_usd": 16.081677,
        "income_usd": 5.981802,
        "short_term_capital_gains_usd": 10.099875,
        "long_term_capital_gains_usd": 0.0,
    }]
