from scripts.validate_leveraged_decay_funding_history import pair_funding_costs, parse_funding_csv, summarize


def test_parse_funding_csv_archive_schema():
    rows = parse_funding_csv("calc_time,funding_interval_hours,last_funding_rate\n1793491200001,8,1E-4\n1793520000001,8,0E-8\n")
    assert rows == [(1793491200001, 0.0001), (1793520000001, 0.0)]


def test_pair_funding_cost_scales_underlying_and_offsets_leveraged_income():
    costs = pair_funding_costs([(10, 0.0001)], [(10, 0.0002)], leverage=2.0)
    assert abs(costs[0] - 0.0003) < 1e-12


def test_summarize_empty_is_explicit():
    assert summarize([]) == {"count": 0}
