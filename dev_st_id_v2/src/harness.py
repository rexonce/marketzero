"""Policy harness and episode simulation.

The harness validates every visible packet before calling a policy.  Hidden truth is
used only by the evaluator-side scoring code in this module and is never inserted
into the packet passed to the policy.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from environment import (
    ACTIONS,
    HORIZON,
    ORDINARY_ACTIONS,
    ActionRecord,
    AuditMessage,
    FeedbackEvent,
    LegalHistory,
    WorldSpec,
    audit_arrival_time,
    informative_audit_mean,
    ordinary_feedback_arrival_time,
    ordinary_observation_mean,
    utility_of_action,
)
from integrity import validate_visible_packet
from noise_oracle import NoiseBundle
from policies import choose_action

EPSILON_ACTION_INDEX = {"B": 0, "S1": 1, "S2": 2, "S3": 3}
CorruptionHook = Callable[[int, str, str], str]


@dataclass(frozen=True)
class EpisodeResult:
    row_id: str
    block_id: int
    cell_id: int
    arm: str
    policy: str
    actions: Tuple[ActionRecord, ...]
    feedback: Tuple[FeedbackEvent, ...]
    audits: Tuple[AuditMessage, ...]
    visible_history: Tuple[dict, ...]
    utility: float
    noise_provenance: dict
    hidden_cell_id: str

    def action_table(self) -> List[dict]:
        return [
            {"time": x.time, "policy_action": x.policy_action, "applied_action": x.applied_action}
            for x in self.actions
        ]


def epsilon_value(noise: NoiseBundle, time: int, action: str) -> float:
    return float(noise.epsilon[time, EPSILON_ACTION_INDEX[action]])


def make_audit_z(world: WorldSpec, noise: NoiseBundle, draw_index: int = 0) -> float:
    eta = noise.eta_for_request(draw_index)
    if world.audit_channel == "informative":
        return informative_audit_mean(world) + eta
    if world.audit_channel == "placebo":
        return 0.6 * noise.placebo_r + eta
    if world.audit_channel == "pure_noise":
        return eta
    raise ValueError(f"unknown audit channel {world.audit_channel}")


def simulate_episode(
    *,
    row_id: str,
    block_id: int,
    cell_id: int,
    arm: str,
    policy_name: str,
    world: WorldSpec,
    noise: NoiseBundle,
    corruption_hook: Optional[CorruptionHook] = None,
) -> EpisodeResult:
    actions: List[ActionRecord] = []
    feedback: List[FeedbackEvent] = []
    audits: List[AuditMessage] = []
    visible_history: List[dict] = []
    audit_request_count = 0
    utility = 0.0

    for t in range(HORIZON):
        history = LegalHistory(
            decision_time=t,
            actions=tuple(actions),
            feedback=tuple(feedback),
            audits=tuple(audits),
            remaining_budget=HORIZON - t,
        )
        packet = history.visible_packet()
        audit_allowed = world.audit_channel != "not_used" and world.timing != "not_applicable"
        expected_delay = audit_arrival_time(0, world.timing) if audit_allowed else None
        validate_visible_packet(packet, expected_audit_delay=expected_delay, audit_allowed=audit_allowed)
        visible_history.append(packet)
        policy_action = choose_action(policy_name, copy.deepcopy(packet))
        if policy_action not in ACTIONS:
            raise ValueError(f"policy returned invalid action {policy_action}")
        applied_action = corruption_hook(t, policy_action, arm) if corruption_hook else policy_action
        if applied_action not in ACTIONS:
            raise ValueError(f"corruption hook returned invalid action {applied_action}")

        quality = utility_of_action(world, applied_action)
        utility += quality
        actions.append(ActionRecord(t, policy_action, applied_action, quality))

        if applied_action in ORDINARY_ACTIONS:
            mean = ordinary_observation_mean(world, applied_action)
            value = mean + epsilon_value(noise, t, applied_action)
            feedback.append(
                FeedbackEvent(
                    action_time=t,
                    action=applied_action,
                    value=value,
                    arrival_time=ordinary_feedback_arrival_time(t),
                )
            )
        elif applied_action == "D12":
            if not audit_allowed:
                raise ValueError("audit request action is forbidden in a no-audit row")
            arrival = audit_arrival_time(t, world.timing)
            draw_index = audit_request_count
            z = make_audit_z(world, noise, draw_index)
            audit_request_count += 1
            audits.append(
                AuditMessage(
                    request_time=t,
                    arrival_time=arrival,
                    z=z,
                    audit_channel=world.audit_channel,
                    eta_stream_id=noise.provenance.get("eta_stream_id"),
                    eta_draw_index=draw_index,
                    r_stream_id=noise.provenance.get("r_stream_id") if world.audit_channel == "placebo" else None,
                    r_draw_index=0 if world.audit_channel == "placebo" else None,
                )
            )

    return EpisodeResult(
        row_id=row_id,
        block_id=block_id,
        cell_id=cell_id,
        arm=arm,
        policy=policy_name,
        actions=tuple(actions),
        feedback=tuple(feedback),
        audits=tuple(audits),
        visible_history=tuple(visible_history),
        utility=float(utility),
        noise_provenance=dict(noise.provenance),
        hidden_cell_id=(
            f"m={world.hidden.m},b={world.hidden.b}"
            if world.family in {"AT", "N0"}
            else f"m={world.hidden.m},rho={world.hidden.rho},b={world.hidden.b},mirror={world.mirror}"
        ),
    )


def behavioral_corruption(time: int, policy_action: str, arm: str) -> str:
    """Frozen behavioral positive-control corruption.

    At t=1, in exactly one paired path, after policy choice and before action
    registration/application, operational S1 is replaced by S2.
    """
    if time == 1 and arm == "corrupted" and policy_action == "S1":
        return "S2"
    return policy_action
