"""Evaluator-side hidden-world construction separated from policy harness."""

from __future__ import annotations

from typing import Tuple

from environment import HiddenState
from noise_oracle import CELLS_AT_N0_BY_ID, CELLS_T_NSYM_BY_ID


def hidden_for_cell(family: str, cell: Tuple, replicate: int = 0) -> HiddenState:
    if family in {"AT", "N0"}:
        # Rho is physically irrelevant in pure-noise ordinary channels. It is
        # exactly balanced by replicate parity for provenance without entering
        # the performance estimand.
        rho = 1 if replicate % 2 == 0 else -1
        return HiddenState(cell[0], rho, float(cell[1]))
    return HiddenState(cell[0], int(cell[1]), float(cell[2]))


def cells_for_family(family: str):
    if family in {"AT", "N0"}:
        return CELLS_AT_N0_BY_ID
    if family in {"T", "NSYM"}:
        return CELLS_T_NSYM_BY_ID
    raise ValueError(family)
