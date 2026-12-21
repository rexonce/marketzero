"""Deterministic noise oracle implementing the frozen RNG contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

PUBLIC_SEED = 20261221
NUMPY_VERSION_REQUIRED = "2.2.6"

PURPOSE_ID = {"performance": 1, "integrity_fixture": 2, "history_metadata": 3}
FAMILY_ID = {"T": 1, "AT": 2, "N0": 3, "NSYM": 4}
TIMING_ID = {"not_applicable": 0, "target": 1, "slow": 2, "late": 3}
NOISE_CHANNEL_ID = {
    "ordinary_epsilon": 1,
    "shared_audit_eta": 2,
    "placebo_R": 3,
    "policy_xi": 4,
    "integrity_corruption": 5,
}

CELL_ID_AT_N0 = {
    ("V", -0.3): 1,
    ("V", 0.3): 2,
    ("I", -0.3): 3,
    ("I", 0.3): 4,
}
CELL_ID_T_NSYM = {
    ("V", 1, -0.3): 1,
    ("V", 1, 0.3): 2,
    ("V", -1, -0.3): 3,
    ("V", -1, 0.3): 4,
    ("I", 1, -0.3): 5,
    ("I", 1, 0.3): 6,
    ("I", -1, -0.3): 7,
    ("I", -1, 0.3): 8,
}

CELLS_AT_N0 = tuple((m, b) for m in ("V", "I") for b in (-0.3, 0.3))
# The numeric IDs above follow the frozen explicit table, not tuple ordering.
CELLS_AT_N0_BY_ID = (
    ("V", -0.3),
    ("V", 0.3),
    ("I", -0.3),
    ("I", 0.3),
)
CELLS_T_NSYM_BY_ID = (
    ("V", 1, -0.3),
    ("V", 1, 0.3),
    ("V", -1, -0.3),
    ("V", -1, 0.3),
    ("I", 1, -0.3),
    ("I", 1, 0.3),
    ("I", -1, -0.3),
    ("I", -1, 0.3),
)


def check_numpy_version() -> None:
    if np.__version__ != NUMPY_VERSION_REQUIRED:
        raise RuntimeError(
            f"NumPy version mismatch: required {NUMPY_VERSION_REQUIRED}, found {np.__version__}"
        )


def cell_id(family: str, cell: Tuple) -> int:
    if family in {"AT", "N0"}:
        return CELL_ID_AT_N0[(cell[0], float(cell[1]))]
    if family in {"T", "NSYM"}:
        return CELL_ID_T_NSYM[(cell[0], int(cell[1]), float(cell[2]))]
    raise ValueError(f"unknown family {family}")


def seed_sequence(
    *,
    purpose: str,
    family: str,
    timing: str,
    cell: int,
    replicate: int,
    noise_channel: str,
) -> np.random.SeedSequence:
    components = [
        PUBLIC_SEED,
        PURPOSE_ID[purpose],
        FAMILY_ID[family],
        TIMING_ID[timing],
        int(cell),
        int(replicate),
        NOISE_CHANNEL_ID[noise_channel],
    ]
    return np.random.SeedSequence(components)


def generator_for(
    *,
    purpose: str,
    family: str,
    timing: str,
    cell: int,
    replicate: int,
    noise_channel: str,
) -> np.random.Generator:
    seq = seed_sequence(
        purpose=purpose,
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel=noise_channel,
    )
    return np.random.Generator(np.random.PCG64DXSM(seq))


def stream_identifier(
    *, purpose: str, family: str, timing: str, cell: int, replicate: int, noise_channel: str
) -> str:
    return (
        f"seed{PUBLIC_SEED}/purpose{PURPOSE_ID[purpose]}/family{FAMILY_ID[family]}"
        f"/timing{TIMING_ID[timing]}/cell{int(cell)}/replicate{int(replicate)}"
        f"/channel{NOISE_CHANNEL_ID[noise_channel]}"
    )


@dataclass(frozen=True)
class NoiseBundle:
    epsilon: np.ndarray
    eta: float
    placebo_r: int
    provenance: Dict[str, object]
    eta_draws: Tuple[float, ...] = ()

    def eta_for_request(self, draw_index: int) -> float:
        if self.eta_draws:
            return float(self.eta_draws[draw_index])
        if draw_index == 0:
            return float(self.eta)
        raise IndexError("noise bundle contains only the first eta draw")


def draw_performance_noise(
    *, family: str, timing: str, cell: int, replicate: int
) -> NoiseBundle:
    """Draw the frozen coupled noise bundle for one performance replicate.

    Arm, policy and mirror identity deliberately do not enter stream IDs.
    """
    eps_rng = generator_for(
        purpose="performance",
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel="ordinary_epsilon",
    )
    epsilon = eps_rng.standard_normal(size=(12, 4), dtype=np.float64)

    eta_rng = generator_for(
        purpose="performance",
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel="shared_audit_eta",
    )
    eta_draws = tuple(float(0.75 * eta_rng.standard_normal(dtype=np.float64)) for _ in range(12))
    eta = eta_draws[0]

    r_rng = generator_for(
        purpose="performance",
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel="placebo_R",
    )
    r_draw = int(r_rng.integers(0, 2))
    placebo_r = -1 if r_draw == 0 else 1

    provenance = {
        "purpose_id": PURPOSE_ID["performance"],
        "family_id": FAMILY_ID[family],
        "timing_id": TIMING_ID[timing],
        "cell_id": int(cell),
        "replicate_id": int(replicate),
        "epsilon_channel_id": NOISE_CHANNEL_ID["ordinary_epsilon"],
        "eta_channel_id": NOISE_CHANNEL_ID["shared_audit_eta"],
        "r_channel_id": NOISE_CHANNEL_ID["placebo_R"],
        "epsilon_stream_id": stream_identifier(purpose="performance", family=family, timing=timing, cell=cell, replicate=replicate, noise_channel="ordinary_epsilon"),
        "eta_stream_id": stream_identifier(purpose="performance", family=family, timing=timing, cell=cell, replicate=replicate, noise_channel="shared_audit_eta"),
        "r_stream_id": stream_identifier(purpose="performance", family=family, timing=timing, cell=cell, replicate=replicate, noise_channel="placebo_R"),
    }
    return NoiseBundle(epsilon=epsilon, eta=eta, placebo_r=placebo_r, provenance=provenance, eta_draws=eta_draws)


def reconstruct_eta(
    *, family: str, timing: str, cell: int, replicate: int, draw_index: int = 0,
    purpose: str = "performance"
) -> float:
    rng = generator_for(
        purpose=purpose,
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel="shared_audit_eta",
    )
    value = 0.0
    for _ in range(draw_index + 1):
        value = float(0.75 * rng.standard_normal(dtype=np.float64))
    return value


def reconstruct_placebo_r(
    *, family: str, timing: str, cell: int, replicate: int, draw_index: int = 0,
    purpose: str = "performance"
) -> int:
    rng = generator_for(
        purpose=purpose,
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel="placebo_R",
    )
    value = 0
    for _ in range(draw_index + 1):
        value = int(rng.integers(0, 2))
    return -1 if value == 0 else 1


def draw_integrity_noise(
    *, family: str, timing: str, cell: int, replicate: int
) -> NoiseBundle:
    eps_rng = generator_for(
        purpose="integrity_fixture", family=family, timing=timing, cell=cell,
        replicate=replicate, noise_channel="ordinary_epsilon",
    )
    epsilon = eps_rng.standard_normal(size=(12, 4), dtype=np.float64)
    eta_rng = generator_for(
        purpose="integrity_fixture", family=family, timing=timing, cell=cell,
        replicate=replicate, noise_channel="shared_audit_eta",
    )
    eta_draws = tuple(float(0.75 * eta_rng.standard_normal(dtype=np.float64)) for _ in range(12))
    eta = eta_draws[0]
    r_rng = generator_for(
        purpose="integrity_fixture", family=family, timing=timing, cell=cell,
        replicate=replicate, noise_channel="placebo_R",
    )
    placebo_r = -1 if int(r_rng.integers(0, 2)) == 0 else 1
    provenance = {
        "purpose_id": PURPOSE_ID["integrity_fixture"],
        "family_id": FAMILY_ID[family],
        "timing_id": TIMING_ID[timing],
        "cell_id": int(cell),
        "replicate_id": int(replicate),
        "epsilon_channel_id": NOISE_CHANNEL_ID["ordinary_epsilon"],
        "eta_channel_id": NOISE_CHANNEL_ID["shared_audit_eta"],
        "r_channel_id": NOISE_CHANNEL_ID["placebo_R"],
        "epsilon_stream_id": stream_identifier(purpose="integrity_fixture", family=family, timing=timing, cell=cell, replicate=replicate, noise_channel="ordinary_epsilon"),
        "eta_stream_id": stream_identifier(purpose="integrity_fixture", family=family, timing=timing, cell=cell, replicate=replicate, noise_channel="shared_audit_eta"),
        "r_stream_id": stream_identifier(purpose="integrity_fixture", family=family, timing=timing, cell=cell, replicate=replicate, noise_channel="placebo_R"),
    }
    return NoiseBundle(epsilon=epsilon, eta=eta, placebo_r=placebo_r, provenance=provenance, eta_draws=eta_draws)


def policy_xi(
    *, family: str, timing: str, cell: int, replicate: int, draw_index: int = 0
) -> float:
    rng = generator_for(
        purpose="performance",
        family=family,
        timing=timing,
        cell=cell,
        replicate=replicate,
        noise_channel="policy_xi",
    )
    value = 0.0
    for _ in range(draw_index + 1):
        value = float(rng.random(dtype=np.float64))
    return value
