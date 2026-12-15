import pandas as pd

from scripts.xstock_basis_paper import (
    desired_panel_from_decisions,
    select_basis_targets,
    trailing_settled_funding_mean,
)


def test_trailing_settled_funding_uses_only_boundary_observations():
    funding = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 08:00", "2026-01-01 16:00"]),
        "last_funding_rate": [0.001, 0.002, 0.010],
    })
    got = trailing_settled_funding_mean(
        funding, pd.Timestamp("2026-01-01 08:00"), events=3, min_events=2
    )
    assert got == 0.0015


def test_select_basis_targets_caps_positive_carry():
    targets = select_basis_targets({"A": 0.003, "B": 0.002, "C": -0.001, "D": 0.001}, 2)
    assert list(targets) == ["A", "B"]
    assert targets["A"] == 0.5


def test_basis_targets_use_negative_exit_hysteresis():
    targets = select_basis_targets(
        {"A": -0.0001, "B": -0.0003, "C": 0.0001},
        2,
        previous_weights={"A": 0.5, "B": 0.5},
        exit_threshold=-0.0002,
    )
    assert list(targets) == ["C", "A"]


def test_decision_panel_is_causal_at_boundary():
    idx = pd.date_range("2026-01-01 00:00", periods=4, freq="4h")
    decisions = [{
        "decision_boundary": "2026-01-01 08:00:00",
        "weights": {"A": 0.125},
    }]
    got = desired_panel_from_decisions(decisions, idx, "A")
    assert got.iloc[:3].sum() == 0.0
    assert got.iloc[3:].eq(0.125).all()


def test_basis_targets_can_freeze_initial_selection():
    targets = select_basis_targets(
        {"A": -0.01, "B": 0.01},
        2,
        previous_weights={"A": 0.125, "B": 0.0},
        freeze_existing=True,
    )
    assert targets == {"A": 0.125}


def test_frozen_selection_requires_same_model_configuration():
    from scripts.xstock_basis_paper import frozen_selection_model_compatible
    current = {
        "selection_funding_events": 270,
        "min_selection_funding_events": 180,
        "max_active_pairs": 8,
        "freeze_after_initial_selection": True,
    }
    assert frozen_selection_model_compatible(dict(current), current)
    changed = dict(current, selection_funding_events=18)
    assert not frozen_selection_model_compatible(changed, current)
    assert not frozen_selection_model_compatible({}, current)


def test_xstock_liquidity_records_multiple_target_sizes(monkeypatch):
    import scripts.xstock_liquidity_recorder as rec

    book = {
        "bids": [["99.9", "100000"], ["99.8", "100000"]],
        "asks": [["100.1", "100000"], ["100.2", "100000"]],
        "ts": "1",
    }
    monkeypatch.setattr(rec, "fetch_swap_instrument", lambda symbol: {"ctVal": "1"})
    monkeypatch.setattr(rec, "fetch_order_book_inst", lambda inst, depth=20: book)
    monkeypatch.setattr(rec, "fetch_funding_rate_snapshot", lambda symbol: {"fundingRate": "0", "fundingTime": "1"})
    out = rec.collect_xstock_liquidity(
        ["NVDAUSDT"], 12500.0, pause_secs=0.0, target_notionals=[12500.0, 25000.0],
    )
    row = out["assets"][0]
    assert out["target_notionals"] == [12500.0, 25000.0]
    assert sorted(row["impact_by_target"]) == ["12500.0", "25000.0"]
    assert row["impact_by_target"]["25000.0"]["target_notional"] == 25000.0
    assert row["impact_by_target"]["25000.0"]["spot_complete"] is True
    assert row["impact_by_target"]["25000.0"]["spot_unfilled_notional"] == 0.0


def test_liquidity_shadow_excludes_incomplete_and_expensive_books():
    from scripts.xstock_basis_paper import select_liquidity_aware_shadow_targets

    trailing = {"A": 0.01, "B": 0.009, "C": 0.008, "D": 0.007}
    liquidity = {
        "A": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 10.0},
        "B": {"spot_complete": False, "perp_complete": True, "entry_two_leg_cost_bps": 5.0},
        "C": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 30.0},
        "D": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 12.0},
    }
    assert select_liquidity_aware_shadow_targets(trailing, liquidity, 2, 25.0) == {"A": 0.5, "D": 0.5}
