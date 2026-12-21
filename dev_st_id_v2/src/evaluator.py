"""Evaluator-side generation and integrity evidence for the frozen matrix.

Hidden truth is confined to evaluator records and scoring.  No hidden field is added
to visible policy packets.  This module deliberately does not compute confidence
intervals or classify outcomes; those interpretation steps happen only after
integrity controls pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np

from environment import HORIZON, WorldSpec, oracle_utility
from harness import EpisodeResult, simulate_episode
from integrity import (
    compare_action_sequences,
    independent_reconstruct_eta,
    independent_reconstruct_placebo_r,
    independent_stream_identifier,
    validate_placebo_pair,
)
from world_generator import cells_for_family, hidden_for_cell
from noise_oracle import (
    CELLS_T_NSYM_BY_ID,
    NoiseBundle,
    cell_id,
    draw_performance_noise,
)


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
    visible_inputs_equal: bool | None = None


def audit_arms(row: dict) -> Tuple[str, ...]:
    if row["audit_channel"] == "informative_vs_placebo":
        return ("informative", "placebo")
    if row["audit_channel"] == "pure_noise":
        return ("pure_noise",)
    return ("not_used",)


def pre_information_actions_equal(left: EpisodeResult, right: EpisodeResult, first_information_time: int | None) -> bool:
    if len(left.actions) != len(right.actions):
        return False
    limit = HORIZON if first_information_time is None else first_information_time
    for a, b in zip(left.actions, right.actions):
        if a.time != b.time:
            return False
        if a.time < limit and a.applied_action != b.applied_action:
            return False
    return True


def pre_information_visible_histories_equal(left: EpisodeResult, right: EpisodeResult, first_information_time: int | None) -> bool:
    if len(left.visible_history) != len(right.visible_history):
        return False
    limit = HORIZON if first_information_time is None else first_information_time
    for lp, rp in zip(left.visible_history, right.visible_history):
        if int(lp["decision_time"]) != int(rp["decision_time"]):
            return False
        if int(lp["decision_time"]) < limit and lp != rp:
            return False
    return True


def post_information_actions_diverge(left: EpisodeResult, right: EpisodeResult, first_information_time: int | None) -> bool:
    if first_information_time is None:
        return False
    for a, b in zip(left.actions, right.actions):
        if a.time >= first_information_time and a.applied_action != b.applied_action:
            return True
    return False


def visible_histories_equal(left: EpisodeResult, right: EpisodeResult) -> bool:
    return len(left.visible_history) == len(right.visible_history) and tuple(left.visible_history) == tuple(right.visible_history)


def _message_provenance(message, channel: str) -> dict:
    if message is None:
        return {}
    if channel == "eta":
        if message.eta_stream_id is None or message.eta_draw_index is None:
            return {}
        return {"stream_id": message.eta_stream_id, "draw_index": message.eta_draw_index}
    if message.r_stream_id is None or message.r_draw_index is None:
        return {}
    return {"stream_id": message.r_stream_id, "draw_index": message.r_draw_index}


def placebo_provenance_record(
    *, row_id: str, family: str, timing: str, cell: Tuple, cid: int, block: int,
    informative: EpisodeResult, placebo: EpisodeResult,
) -> dict:
    """Validate actual recorded message provenance against independently rebuilt IDs."""
    expected_eta = {
        "stream_id": independent_stream_identifier(
            purpose="performance", family=family, timing=timing, cell=cid,
            replicate=block, noise_channel="shared_audit_eta",
        ),
        "draw_index": 0,
    }
    expected_r = {
        "stream_id": independent_stream_identifier(
            purpose="performance", family=family, timing=timing, cell=cid,
            replicate=block, noise_channel="placebo_R",
        ),
        "draw_index": 0,
    }
    zi_msgs = [a for a in informative.audits if a.request_time == 0]
    zp_msgs = [a for a in placebo.audits if a.request_time == 0]
    base = {
        "type": "placebo_provenance_check",
        "row_id": row_id,
        "block_id": block,
        "cell_id": cid,
        "eta_provenance_informative": _message_provenance(zi_msgs[0] if len(zi_msgs) == 1 else None, "eta"),
        "eta_provenance_placebo": _message_provenance(zp_msgs[0] if len(zp_msgs) == 1 else None, "eta"),
        "r_provenance": _message_provenance(zp_msgs[0] if len(zp_msgs) == 1 else None, "r"),
        "expected_eta_provenance": expected_eta,
        "expected_r_provenance": expected_r,
    }
    if len(zi_msgs) != 1 or len(zp_msgs) != 1:
        return {
            **base,
            "pass": False,
            "details": {"reason": "missing_or_duplicate_audit_message", "informative_count": len(zi_msgs), "placebo_count": len(zp_msgs)},
        }

    zi_msg = zi_msgs[0]
    zp_msg = zp_msgs[0]
    hidden = hidden_for_cell(family, cell, block)
    eta_reconstructed = independent_reconstruct_eta(family=family, timing=timing, cell=cid, replicate=block, draw_index=0)
    r_reconstructed = independent_reconstruct_placebo_r(family=family, timing=timing, cell=cid, replicate=block, draw_index=0)
    reconstructed_zi = 0.6 * hidden.s_m + eta_reconstructed
    reconstructed_zp = 0.6 * r_reconstructed + eta_reconstructed
    ok, details = validate_placebo_pair(
        z_informative=zi_msg.z,
        z_placebo=zp_msg.z,
        s_m=hidden.s_m,
        placebo_r=r_reconstructed,
        eta_provenance_informative=_message_provenance(zi_msg, "eta"),
        eta_provenance_placebo=_message_provenance(zp_msg, "eta"),
        r_provenance=_message_provenance(zp_msg, "r"),
        expected_eta_provenance=expected_eta,
        expected_r_provenance=expected_r,
        reconstructed_z_informative=reconstructed_zi,
        reconstructed_z_placebo=reconstructed_zp,
    )
    return {**base, "pass": bool(ok), "details": details}


def first_differential_audit_information_time(left: EpisodeResult, right: EpisodeResult) -> int | None:
    """First in-horizon time at which paired audit-message content actually differs."""
    left_msgs = sorted(left.audits, key=lambda x: (x.request_time, x.arrival_time))
    right_msgs = sorted(right.audits, key=lambda x: (x.request_time, x.arrival_time))
    for a, b in zip(left_msgs, right_msgs):
        if a.request_time != b.request_time or a.arrival_time != b.arrival_time:
            return min(a.arrival_time, b.arrival_time) if min(a.arrival_time, b.arrival_time) < HORIZON else None
        if a.z != b.z and a.arrival_time < HORIZON:
            return a.arrival_time
    return None


def generate_performance_row(row: dict) -> Iterator[object]:
    """Yield raw EpisodeResult, InvarianceRecord and provenance-check dictionaries."""
    family = row["family"]
    timing = row["timing"]
    row_id = row["row_id"]
    policies = list(row["policies"])
    n_blocks = int(row.get("independent_blocks", 8192))

    for block in range(n_blocks):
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
                left = results[("informative", "audit1_then_commit")]
                right = results[("placebo", "audit1_then_commit")]
                first_information_time = first_differential_audit_information_time(left, right)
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
                    visible_inputs_equal=pre_information_visible_histories_equal(left, right, first_information_time),
                )
                yield placebo_provenance_record(
                    row_id=row_id, family=family, timing=timing, cell=cell, cid=cid,
                    block=block, informative=left, placebo=right,
                )


def iter_nsym_control(row: dict) -> Iterator[object]:
    family = "NSYM"
    timing = row["timing"]
    row_id = row["row_id"]
    policies = list(row["policies"])
    for replicate in range(int(row.get("pairs_per_base_state", 8192))):
        for cell in CELLS_T_NSYM_BY_ID:
            cid = cell_id(family, cell)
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
                inputs_equal = visible_histories_equal(left, right)
                yield left
                yield right
                yield InvarianceRecord(
                    row_id=row_id,
                    pair_id=f"rep{replicate}-cell{cid}-{policy}",
                    policy=policy,
                    first_information_time=None,
                    mismatch_time=comp.first_mismatch_time,
                    pre_information_equal=pre_information_actions_equal(left, right, None),
                    post_information_divergence=False,
                    matched=comp.matched,
                    visible_inputs_equal=inputs_equal,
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
