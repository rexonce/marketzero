"""Phase 3: Automated Novel Alpha Discovery Engine for multi-stock equities."""
from .grammar import (
    BINARY_OPS,
    BINARY_ROLLING_OPS,
    ROLLING_OPS,
    TERMINALS,
    UNARY_OPS,
    WINDOWS,
    AlphaExpr,
    crossover_expr,
    extract_base_panels,
    mutate_expr,
    random_expr,
)
from .metrics import (
    AlphaMetrics,
    evaluate_alpha,
    forward_returns,
    panel_correlation,
    rank_ic_series,
    signal_to_weights,
)
from .search import (
    AlphaPool,
    AlphaSearchEngine,
    DiscoveredAlpha,
    SearchConfig,
    augment_equity_features,
)

__all__ = [
    "TERMINALS",
    "UNARY_OPS",
    "ROLLING_OPS",
    "BINARY_OPS",
    "BINARY_ROLLING_OPS",
    "WINDOWS",
    "AlphaExpr",
    "extract_base_panels",
    "random_expr",
    "mutate_expr",
    "crossover_expr",
    "AlphaMetrics",
    "forward_returns",
    "signal_to_weights",
    "rank_ic_series",
    "evaluate_alpha",
    "panel_correlation",
    "SearchConfig",
    "DiscoveredAlpha",
    "AlphaPool",
    "AlphaSearchEngine",
    "augment_equity_features",
]
