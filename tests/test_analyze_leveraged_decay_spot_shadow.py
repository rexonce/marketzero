from scripts.analyze_leveraged_decay_spot_shadow import sweep_quantity


def test_sweep_quantity_walks_multiple_levels():
    row = sweep_quantity([[10.0, 1.0], [11.0, 2.0]], 2.0)
    assert row["complete"] is True
    assert row["vwap"] == 10.5
    assert row["notional_usd"] == 21.0
