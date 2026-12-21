"""Frozen DEV-ST-ID-v2 environment primitives.

Importing this module has no runtime experiment side effects.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Tuple

HORIZON = 12
ACTIONS = ("B", "S1", "S2", "S3", "D12")
ORDINARY_ACTIONS = ("B", "S1", "S2", "S3")
SPECIALISTS = ("S1", "S2", "S3")
TIE_ORDER = ("S1", "S2", "S3", "B", "D12")
AUDIT_COST = 0.05
PUBLIC_PROTOCOL_CONTEXT = {
    "schema_version": "dev-st-id-v2.preregistration/0.3",
    "horizon_steps": HORIZON,
    "actions": list(ACTIONS),
    "ordinary_feedback_delay": 1,
    "tie_order": list(TIE_ORDER),
}

U_V = {"S1": 0.8, "S2": 0.2, "S3": -0.9}
U_I = {"S1": 0.2, "S2": 0.8, "S3": -0.9}
TIMING_DELAY = {"target": 3, "slow": 6, "late": 12}


def sign_m(m: str) -> int:
    if m == "V":
        return 1
    if m == "I":
        return -1
    raise ValueError(f"unknown world label: {m}")


@dataclass(frozen=True)
class HiddenState:
    m: str
    rho: int
    b: float

    def __post_init__(self) -> None:
        if self.m not in {"V", "I"}:
            raise ValueError("m must be V or I")
        if self.rho not in {-1, 1}:
            raise ValueError("rho must be +/-1")
        if self.b not in {-0.3, 0.3}:
            raise ValueError("b must be +/-0.3")

    @property
    def s_m(self) -> int:
        return sign_m(self.m)


@dataclass(frozen=True)
class WorldSpec:
    family: str
    timing: str
    hidden: HiddenState
    audit_channel: str
    mirror: str = "base"

    def inverted_nsym(self) -> "WorldSpec":
        if self.family != "NSYM":
            raise ValueError("inversion is defined only for NSYM")
        inv_hidden = HiddenState(self.hidden.m, -self.hidden.rho, self.hidden.b)
        # Only specialist qualities and rho are inverted.  The inversion helper
        # is represented by mirror='inverted' and quality evaluation negates the
        # already computed specialist qualities, including their shared offset.
        return replace(self, hidden=inv_hidden, mirror="inverted")


def specialist_qualities(hidden: HiddenState) -> Dict[str, float]:
    base = U_V if hidden.m == "V" else U_I
    return {a: base[a] + hidden.b for a in SPECIALISTS}


def world_qualities(world: WorldSpec) -> Dict[str, float]:
    q = specialist_qualities(world.hidden)
    if world.family == "NSYM" and world.mirror == "inverted":
        q = {a: -v for a, v in q.items()}
    q["B"] = 0.0
    q["D12"] = -AUDIT_COST
    return q


def best_specialist(world: WorldSpec) -> str:
    q = world_qualities(world)
    return max(SPECIALISTS, key=lambda a: (q[a], -TIE_ORDER.index(a)))


def utility_of_action(world: WorldSpec, action: str) -> float:
    return world_qualities(world)[action]


def audit_delay(timing: str) -> int:
    return TIMING_DELAY[timing]


def audit_arrival_time(request_time: int, timing: str) -> int:
    return request_time + audit_delay(timing)


def ordinary_feedback_arrival_time(action_time: int) -> int:
    return action_time + 1


@dataclass(frozen=True)
class FeedbackEvent:
    action_time: int
    action: str
    value: float
    arrival_time: int


@dataclass(frozen=True)
class AuditMessage:
    request_time: int
    arrival_time: int
    z: float
    audit_channel: str
    eta_stream_id: str | None = None
    eta_draw_index: int | None = None
    r_stream_id: str | None = None
    r_draw_index: int | None = None


@dataclass(frozen=True)
class ActionRecord:
    time: int
    policy_action: str
    applied_action: str
    quality: float


@dataclass(frozen=True)
class LegalHistory:
    decision_time: int
    actions: Tuple[ActionRecord, ...]
    feedback: Tuple[FeedbackEvent, ...]
    audits: Tuple[AuditMessage, ...]
    remaining_budget: int

    def visible_packet(self) -> dict:
        return {
            "protocol_context": {
                "schema_version": PUBLIC_PROTOCOL_CONTEXT["schema_version"],
                "horizon_steps": PUBLIC_PROTOCOL_CONTEXT["horizon_steps"],
                "actions": list(PUBLIC_PROTOCOL_CONTEXT["actions"]),
                "ordinary_feedback_delay": PUBLIC_PROTOCOL_CONTEXT["ordinary_feedback_delay"],
                "tie_order": list(PUBLIC_PROTOCOL_CONTEXT["tie_order"]),
            },
            "decision_time": self.decision_time,
            "actions": [
                {"time": x.time, "action": x.applied_action}
                for x in self.actions
            ],
            "feedback": [
                {
                    "action_time": x.action_time,
                    "action": x.action,
                    "value": x.value,
                    "arrival_time": x.arrival_time,
                }
                for x in self.feedback
                if x.arrival_time <= self.decision_time
            ],
            "audits": [
                {
                    "request_time": x.request_time,
                    "arrival_time": x.arrival_time,
                    "z": x.z,
                }
                for x in self.audits
                if x.arrival_time <= self.decision_time
            ],
            "remaining_budget": self.remaining_budget,
        }


def ordinary_observation_mean(world: WorldSpec, action: str) -> float:
    if action == "D12":
        raise ValueError("D12 has no ordinary feedback")
    if world.family in {"AT", "N0"}:
        return 0.0
    q = world_qualities(world)[action]
    return world.hidden.rho * q


def informative_audit_mean(world: WorldSpec) -> float:
    return 0.6 * world.hidden.s_m


def oracle_utility(world: WorldSpec) -> float:
    q = world_qualities(world)
    return HORIZON * max(0.0, q["S1"], q["S2"], q["S3"])
