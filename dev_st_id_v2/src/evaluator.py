"""Evaluator-side orchestration for the frozen evaluation matrix.

Hidden truth is confined to evaluator records and scoring.  No hidden field is added
to visible policy packets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np

from environment import HORIZON, WorldSpec, oracle_utility
from harness import EpisodeResult, simulate_episode
from integrity import compare_action_sequences, validate_placebo_pair
from world_generator import cells_for_family, hidden_for_cell
from noise_oracle import (
    CELLS_T_NSYM_BY_ID,
    NoiseBundle,
    cell_id,
    draw_performance_noise,
    reconstruct_eta,
    reconstruct_placebo_r,
)


@dataclass(frozen=True)
class CellDifference:
    row_id: str
    block_id: int
    cell_id: int
    contrast_id: str
    value: float
    weight: float


@dataclass(frozen=True)
class BlockDifference:
    row_id: str
    block_id: int
    contrast_id: str
    value: float


@dataclass(frozen=True)
class InvarianceRecord:
    row_id: str
    pair_id: str
    policy: str
    first_information_time: int | None
    mismatch_time: int | None
    pre_information_equal: bool
    post_information_divergence: bool
    matched: bool


def audit_arms(row: dict) -> Tuple[str, ...]:
    if row["audit_channel"] == "informative_vs_placebo":
        return ("informative", "placebo")
    if row["audit_channel"] == "pure_noise":
        return ("pure_noise",)
    return ("not_used",)


def pre_information_actions_equal(left: EpisodeResult, right: EpisodeResult, first_information_time: int | None) -> bool:
    limit = HORIZON if first_information_time is None else first_information_time
    for a, b in zip(left.actions, right.actions):
        if a.time < limit and a.applied_action != b.applied_action:
            return False
    return True


def post_information_actions_diverge(left: EpisodeResult, right: EpisodeResult, first_information_time: int | None) -> bool:
    if first_information_time is None:
        return False
    for a, b in zip(left.actions, right.actions):
        if a.time >= first_information_time and a.applied_action != b.applied_action:
            return True
    return False


def iter_performance_row(row: dict) -> Iterator[object]:
    """Yield EpisodeResult, CellDifference and BlockDifference objects.

    Reference policies that do not consume audit content are evaluated in the
    informative arm only; audit1 is evaluated in both arms for paired contrasts.
    """
    family = row["family"]
    timing = row["timing"]
    row_id = row["row_id"]
    policies = list(row["policies"])
    n_blocks = int(row.get("independent_blocks", 8192))
    weight = float(row.get("cell_weights", 1.0 / len(cells_for_family(family))))

    for block in range(n_blocks):
        combined = 0.0
        combined_reference = 0.0
        combined_audit_gross = 0.0
        combined_audit_vs_pair = 0.0
        for cell in cells_for_family(family):
            cid = cell_id(family, cell)
            noise = draw_performance_noise(family=family, timing=timing, cell=cid, replicate=block)
            results: Dict[Tuple[str, str], EpisodeResult] = {}
            for arm in audit_arms(row):
                world = WorldSpec(
                    family=family,
                    timing=timing,
                    hidden=hidden_for_cell(family, cell, block),
                    audit_channel=arm if arm in {"informative", "placebo"} else row["audit_channel"],
                )
                for policy in policies:
                    if policy != "audit1_then_commit" and arm != audit_arms(row)[0]:
                        continue
                    result = simulate_episode(
                        row_id=row_id,
                        block_id=block,
                        cell_id=cid,
                        arm=arm,
                        policy_name=policy,
                        world=world,
                        noise=noise,
                    )
                    results[(arm, policy)] = result
                    yield result

            if ("informative", "audit1_then_commit") in results and ("placebo", "audit1_then_commit") in results:
                diff = results[("informative", "audit1_then_commit")].utility - results[("placebo", "audit1_then_commit")].utility
                combined += weight * diff
                yield CellDifference(row_id, block, cid, "primary_informative_minus_placebo", float(diff), weight)

                left = results[("informative", "audit1_then_commit")]
                right = results[("placebo", "audit1_then_commit")]
                scheduled_arrival = next((a.arrival_time for a in left.audits if a.request_time == 0), None)
                audit_information_time = scheduled_arrival if scheduled_arrival is not None and scheduled_arrival < HORIZON else None
                # This invariance clock is arm-differential: shared ordinary feedback
                # enters identical legal histories and cannot itself separate paired arms.
                first_information_time = audit_information_time
                comp = compare_action_sequences(left.action_table(), right.action_table())
                yield InvarianceRecord(
                    row_id=row_id,
                    pair_id=f"block{block}-cell{cid}",
                    policy="audit1_then_commit",
                    first_information_time=first_information_time,
                    mismatch_time=comp.first_mismatch_time,
                    pre_information_equal=pre_information_actions_equal(left, right, first_information_time),
                    post_information_divergence=post_information_actions_diverge(left, right, first_information_time),
                    matched=comp.matched,
                )

                # Validator-only provenance control for every paired audit message.
                zi = next((a.z for a in results[("informative", "audit1_then_commit")].audits if a.request_time == 0), None)
                zp = next((a.z for a in results[("placebo", "audit1_then_commit")].audits if a.request_time == 0), None)
                if zi is not None and zp is not None:
                    hidden = hidden_for_cell(family, cell, block)
                    eta_prov = {"stream_id": noise.provenance["eta_stream_id"], "draw_index": 0}
                    r_prov = {"stream_id": noise.provenance["r_stream_id"], "draw_index": 0}
                    eta_reconstructed = reconstruct_eta(
                        family=family, timing=timing, cell=cid, replicate=block, draw_index=0
                    )
                    r_reconstructed = reconstruct_placebo_r(
                        family=family, timing=timing, cell=cid, replicate=block, draw_index=0
                    )
                    reconstructed_zi = 0.6 * hidden.s_m + eta_reconstructed
                    reconstructed_zp = 0.6 * r_reconstructed + eta_reconstructed
                    ok, details = validate_placebo_pair(
                        z_informative=zi,
                        z_placebo=zp,
                        s_m=hidden.s_m,
                        placebo_r=r_reconstructed,
                        shared_eta=True,
                        eta_provenance_informative=eta_prov,
                        eta_provenance_placebo=eta_prov,
                        r_provenance=r_prov,
                        reconstructed_z_informative=reconstructed_zi,
                        reconstructed_z_placebo=reconstructed_zp,
                    )
                    yield {
                        "type": "placebo_provenance_check",
                        "row_id": row_id,
                        "block_id": block,
                        "cell_id": cid,
                        "pass": bool(ok),
                        "eta_provenance": eta_prov,
                        "r_provenance": r_prov,
                        "details": details,
                    }

            first_arm = audit_arms(row)[0]
            if family == "T" and (first_arm, "pair_abs12_structure_aware") in results and (first_arm, "fixed_S1") in results:
                ref_diff = results[(first_arm, "pair_abs12_structure_aware")].utility - results[(first_arm, "fixed_S1")].utility
                combined_reference += weight * ref_diff
                yield CellDifference(row_id, block, cid, "reference_pair_abs12_minus_fixed", float(ref_diff), weight)
            if row["audit_channel"] == "informative_vs_placebo" and (first_arm, "audit1_then_commit") in results and (first_arm, "fixed_S1") in results:
                gross_diff = results[(first_arm, "audit1_then_commit")].utility - results[(first_arm, "fixed_S1")].utility
                combined_audit_gross += weight * gross_diff
                yield CellDifference(row_id, block, cid, "diagnostic_audit1_minus_fixed_same_arm", float(gross_diff), weight)
            if family == "T" and row["audit_channel"] == "informative_vs_placebo" and (first_arm, "audit1_then_commit") in results and (first_arm, "pair_abs12_structure_aware") in results:
                avp_diff = results[(first_arm, "audit1_then_commit")].utility - results[(first_arm, "pair_abs12_structure_aware")].utility
                combined_audit_vs_pair += weight * avp_diff
                yield CellDifference(row_id, block, cid, "diagnostic_audit1_minus_pair_abs12_same_arm", float(avp_diff), weight)

        if family == "T":
            yield BlockDifference(row_id, block, "reference_pair_abs12_minus_fixed", float(combined_reference))
        if row["audit_channel"] == "informative_vs_placebo":
            yield BlockDifference(row_id, block, "diagnostic_audit1_minus_fixed_same_arm", float(combined_audit_gross))
            if family == "T":
                yield BlockDifference(row_id, block, "diagnostic_audit1_minus_pair_abs12_same_arm", float(combined_audit_vs_pair))
            yield BlockDifference(row_id, block, "primary_informative_minus_placebo", float(combined))


def iter_nsym_control(row: dict) -> Iterator[InvarianceRecord]:
    family = "NSYM"
    timing = row["timing"]
    row_id = row["row_id"]
    policies = list(row["policies"])
    for cell in CELLS_T_NSYM_BY_ID:
        cid = cell_id(family, cell)
        for replicate in range(int(row.get("pairs_per_base_state", 8192))):
            noise = draw_performance_noise(family=family, timing=timing, cell=cid, replicate=replicate)
            base_world = WorldSpec(family, timing, hidden_for_cell(family, cell, replicate), "pure_noise", mirror="base")
            inverted_world = base_world.inverted_nsym()
            for policy in policies:
                left = simulate_episode(
                    row_id=row_id, block_id=replicate, cell_id=cid, arm="base", policy_name=policy,
                    world=base_world, noise=noise,
                )
                right = simulate_episode(
                    row_id=row_id, block_id=replicate, cell_id=cid, arm="inverted", policy_name=policy,
                    world=inverted_world, noise=noise,
                )
                comp = compare_action_sequences(left.action_table(), right.action_table())
                mismatch = comp.first_mismatch_time
                yield left
                yield right
                yield InvarianceRecord(
                    row_id=row_id,
                    pair_id=f"cell{cid}-rep{replicate}-{policy}",
                    policy=policy,
                    first_information_time=None,
                    mismatch_time=mismatch,
                    pre_information_equal=pre_information_actions_equal(left, right, None),
                    post_information_divergence=False,
                    matched=comp.matched,
                )


def deterministic_noiseless_noise() -> NoiseBundle:
    return NoiseBundle(
        epsilon=np.zeros((12, 4), dtype=np.float64),
        eta=0.0,
        placebo_r=1,
        provenance={"purpose_id": 0, "family_id": 0, "timing_id": 0, "cell_id": 0, "replicate_id": 0},
        eta_draws=(0.0,) * 12,
    )


def iter_noiseless_geometric_episodes(row: dict):
    noise = deterministic_noiseless_noise()
    for cell in CELLS_T_NSYM_BY_ID:
        hidden = hidden_for_cell("T", cell, 0)
        world = WorldSpec("T", row.get("timing", "not_applicable"), hidden, row.get("audit_channel", "not_used"))
        cid = cell_id("T", cell)
        result = simulate_episode(
            row_id=row["row_id"], block_id=0, cell_id=cid, arm="noiseless",
            policy_name="geometric3_diagnostic", world=world, noise=noise,
        )
        from environment import world_qualities
        q = world_qualities(world)
        optimal = max(("S1", "S2", "S3"), key=lambda a: (q[a], -("S1", "S2", "S3").index(a)))
        chosen = result.actions[3].applied_action
        record = {
            "row_id": row["row_id"],
            "cell_id": cid,
            "utility": result.utility,
            "chosen_specialist": chosen,
            "optimal_specialist": optimal,
            "success": chosen == optimal,
            "oracle_utility": oracle_utility(world),
        }
        yield result, record


def evaluate_noiseless_geometric(row: dict) -> List[dict]:
    return [record for _, record in iter_noiseless_geometric_episodes(row)]
