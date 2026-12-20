from scripts.validate_leveraged_decay_funding_history import pair_funding_costs, parse_funding_csv, summarize


def test_parse_funding_csv_archive_schema():
    rows = parse_funding_csv("calc_time,funding_interval_hours,last_funding_rate\n1793491200001,8,1E-4\n1793520000001,8,0E-8\n")
    assert rows == [(1793491200001, 0.0001), (1793520000001, 0.0)]


def test_pair_funding_cost_scales_underlying_and_offsets_leveraged_income():
    costs = pair_funding_costs([(10, 0.0001)], [(10, 0.0002)], leverage=2.0)
    assert abs(costs[0] - 0.0003) < 1e-12


def test_summarize_empty_is_explicit():
    assert summarize([]) == {"count": 0}

from scripts.validate_leveraged_decay_funding_history import aligned_funding_summary, parse_funding_csv_full


def test_parse_funding_csv_full_preserves_interval_hours():
    rows = parse_funding_csv_full("calc_time,funding_interval_hours,last_funding_rate\n10,1,1E-4\n")
    assert rows == [(10, 0.0001, 1.0)]


def test_asymmetric_settlement_frequency_counts_underlying_only_cashflows():
    # One hour span, four hourly underlying settlements at 1bp and one eight-hour
    # leveraged settlement at 1bp. Scaling the underlying by 2x gives total cost 7bp.
    lev = [(0, 0.0001, 8.0)]
    und = [(0, 0.0001, 1.0), (900000, 0.0001, 1.0), (1800000, 0.0001, 1.0), (2700000, 0.0001, 1.0), (3600000, 0.0, 8.0)]
    # Force the overlapping endpoint into both series without changing the four positive funding events.
    lev.append((3600000, 0.0, 8.0))
    row = aligned_funding_summary(lev, und)
    assert row["underlying_settlements"] == 5
    assert abs(row["total_cost_bp"] - 7.0) < 1e-8
