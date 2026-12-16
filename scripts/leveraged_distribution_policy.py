"""Conservative leveraged-distribution event-carry policy calculations."""
from __future__ import annotations


CONFIDENCE_WEIGHTS = {
    "high": 1.0,
    "medium": 1.0,
    "medium_low": 1.0,
    "low": 0.75,
    "very_low": 0.5,
    "no_evidence": 0.0,
    "negative_control": 0.0,
}


def mid_quote(row: dict) -> float | None:
    try:
        bid = float(row["bid"])
        ask = float(row["ask"])
    except (KeyError, TypeError, ValueError):
        return None
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return None
    return (bid + ask) / 2.0


def spread_bp(row: dict) -> float | None:
    mid = mid_quote(row)
    if mid is None:
        return None
    return (float(row["ask"]) - float(row["bid"])) / mid * 10_000.0


def basis_bp(spot: dict, perp: dict) -> float | None:
    spot_mid = mid_quote(spot)
    perp_mid = mid_quote(perp)
    if spot_mid is None or perp_mid is None:
        return None
    return (perp_mid / spot_mid - 1.0) * 10_000.0


def distribution_net70_bp(amount_row: dict | None, forecast_row: dict | None, spot_mid: float) -> tuple[float, str]:
    """Net-of-30%-withholding expected distribution in bp of spot notional."""
    if amount_row is not None:
        try:
            amount = float(amount_row.get("dividend_rate_usd"))
            if amount > 0.0 and spot_mid > 0.0:
                return amount / spot_mid * 10_000.0 * 0.7, "point_in_time_amount"
        except (TypeError, ValueError):
            pass
    if forecast_row is not None:
        try:
            source = "ensemble_forecast" if forecast_row.get("freeze_type") == "leveraged_distribution_ensemble_forecast" else "trailing_forecast"
            weight = CONFIDENCE_WEIGHTS.get(str(forecast_row.get("confidence") or "low"), 0.75)
            return float(forecast_row.get("net_70pct_forecast_yield_bp") or 0.0) * weight, source + f"_confidence_x{weight:g}"
        except (TypeError, ValueError):
            pass
    return 0.0, "no_amount_evidence"


def expected_edge_bp(
    net70_distribution_bp: float,
    visible_spread_cost_bp: float,
    entry_basis_bp: float,
    latest_funding_rate: float,
    fixed_roundtrip_fee_bp: float = 28.0,
    safety_margin_bp: float = 10.0,
    funding_settlements: int = 3,
) -> dict:
    """Conservative pre-decision edge decomposition for long spot / short perp.

    Positive funding is received by the short, so it is a negative cost.  The
    basis term charges only a pre-event perpetual discount; positive entry
    basis is not credited as profit because convergence is uncertain.
    """
    basis_discount_cost_bp = max(0.0, -float(entry_basis_bp))
    funding_cost_bp = -float(latest_funding_rate) * 10_000.0 * int(funding_settlements)
    edge = (
        float(net70_distribution_bp)
        - float(fixed_roundtrip_fee_bp)
        - float(visible_spread_cost_bp)
        - basis_discount_cost_bp
        - funding_cost_bp
        - float(safety_margin_bp)
    )
    return {
        "expected_net_edge_bp": edge,
        "basis_discount_cost_bp": basis_discount_cost_bp,
        "funding_cost_bp": funding_cost_bp,
        "fixed_roundtrip_fee_bp": float(fixed_roundtrip_fee_bp),
        "safety_margin_bp": float(safety_margin_bp),
    }
