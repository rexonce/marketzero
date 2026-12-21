"""Information-integrity schema, provenance and comparator controls."""

from __future__ import annotations

import math
import sys

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from environment import ACTIONS, HORIZON, ORDINARY_ACTIONS, TIE_ORDER

EPS64 = sys.float_info.epsilon

ALLOWED_PACKET_KEYS = {"protocol_context", "decision_time", "actions", "feedback", "audits", "remaining_budget"}
ALLOWED_PROTOCOL_CONTEXT_KEYS = {"schema_version", "horizon_steps", "actions", "ordinary_feedback_delay", "tie_order"}
ALLOWED_ACTION_KEYS = {"time", "action"}
ALLOWED_FEEDBACK_KEYS = {"action_time", "action", "value", "arrival_time"}
ALLOWED_AUDIT_KEYS = {"request_time", "arrival_time", "z"}
FORBIDDEN_KEY_FRAGMENTS = (
    "hidden",
    "best_action",
    "provenance",
    "seed",
    "rng",
    "rho",
    "m_world",
    "true_q",
    "qualities",
)


class SchemaViolation(ValueError):
    pass


def _reject_forbidden_key(key: str) -> None:
    lowered = key.lower()
    if lowered in {"q", "m", "b"} or any(part in lowered for part in FORBIDDEN_KEY_FRAGMENTS):
        raise SchemaViolation(f"forbidden visible-packet key: {key}")


def _validate_dict_keys(obj: dict, allowed: set, context: str) -> None:
    if not isinstance(obj, dict):
        raise SchemaViolation(f"{context} must be a dictionary")
    for key in obj:
        _reject_forbidden_key(str(key))
        if key not in allowed:
            raise SchemaViolation(f"unexpected key in {context}: {key}")


def validate_visible_packet(packet: dict, *, expected_audit_delay: int | None = None, audit_allowed: bool = True) -> None:
    if not isinstance(packet, dict):
        raise SchemaViolation("visible packet must be a dictionary")
    _validate_dict_keys(packet, ALLOWED_PACKET_KEYS, "packet")
    missing = ALLOWED_PACKET_KEYS - set(packet)
    if missing:
        raise SchemaViolation(f"missing required visible-packet keys: {sorted(missing)}")
    _validate_dict_keys(packet["protocol_context"], ALLOWED_PROTOCOL_CONTEXT_KEYS, "protocol_context")
    missing_context = ALLOWED_PROTOCOL_CONTEXT_KEYS - set(packet["protocol_context"])
    if missing_context:
        raise SchemaViolation(f"missing required protocol-context keys: {sorted(missing_context)}")
    context = packet["protocol_context"]
    if context["schema_version"] != "dev-st-id-v2.preregistration/0.3":
        raise SchemaViolation("protocol schema version is not the frozen public context")
    if context["horizon_steps"] != HORIZON or context["ordinary_feedback_delay"] != 1:
        raise SchemaViolation("protocol timing context differs from the frozen public context")
    if not isinstance(context["actions"], list) or not isinstance(context["tie_order"], list):
        raise SchemaViolation("protocol action/tie-order context must be lists")
    if tuple(context["actions"]) != ACTIONS or tuple(context["tie_order"]) != TIE_ORDER:
        raise SchemaViolation("protocol action/tie-order context differs from the frozen public context")
    if not isinstance(packet["decision_time"], int) or not 0 <= packet["decision_time"] <= 11:
        raise SchemaViolation("decision_time must be an integer in 0..11")
    if not isinstance(packet["remaining_budget"], int) or packet["remaining_budget"] != 12 - packet["decision_time"]:
        raise SchemaViolation("remaining_budget must equal 12-decision_time")
    if not isinstance(packet["actions"], list) or not isinstance(packet["feedback"], list) or not isinstance(packet["audits"], list):
        raise SchemaViolation("actions, feedback and audits must be lists")
    decision_time = packet["decision_time"]
    expected_action_time = 0
    for item in packet.get("actions", []):
        _validate_dict_keys(item, ALLOWED_ACTION_KEYS, "actions[]")
        if set(item) != ALLOWED_ACTION_KEYS:
            raise SchemaViolation("action entry keys must be exactly time/action")
        if not isinstance(item["time"], int) or item["action"] not in ACTIONS:
            raise SchemaViolation("invalid action entry types")
        if item["time"] != expected_action_time or item["time"] >= decision_time:
            raise SchemaViolation("action history must exactly cover times 0..decision_time-1")
        expected_action_time += 1
    if expected_action_time != decision_time:
        raise SchemaViolation("action history is incomplete for the current decision time")
    action_by_time = {item["time"]: item["action"] for item in packet.get("actions", [])}
    feedback_by_action_time = {}
    for item in packet.get("feedback", []):
        _validate_dict_keys(item, ALLOWED_FEEDBACK_KEYS, "feedback[]")
        if set(item) != ALLOWED_FEEDBACK_KEYS:
            raise SchemaViolation("feedback entry keys are incomplete or unexpected")
        if not isinstance(item["action_time"], int) or not isinstance(item["arrival_time"], int) or not finite_float(item["value"]):
            raise SchemaViolation("invalid feedback entry types")
        if item["action"] not in ORDINARY_ACTIONS:
            raise SchemaViolation("feedback action must be ordinary")
        if not 0 <= item["action_time"] < decision_time or item["arrival_time"] != item["action_time"] + 1:
            raise SchemaViolation("feedback timing violates the one-step arrival contract")
        if item["arrival_time"] > decision_time:
            raise SchemaViolation("unarrived feedback is not legal visible history")
        if item["action_time"] in feedback_by_action_time:
            raise SchemaViolation("duplicate feedback message for one action")
        if action_by_time.get(item["action_time"]) != item["action"]:
            raise SchemaViolation("feedback message lacks the corresponding recorded ordinary action")
        feedback_by_action_time[item["action_time"]] = True
    for action_time, action in action_by_time.items():
        if action in ORDINARY_ACTIONS and action_time + 1 <= decision_time and action_time not in feedback_by_action_time:
            raise SchemaViolation("arrived feedback is missing from visible history")
    audit_request_actions = {}
    for item in packet.get("actions", []):
        if item["action"] == "D12":
            if item["time"] in audit_request_actions:
                raise SchemaViolation("duplicate audit-request action time in visible history")
            audit_request_actions[item["time"]] = True
    if not audit_allowed:
        if audit_request_actions or packet.get("audits"):
            raise SchemaViolation("audit requests/messages are forbidden in a no-audit row")
    seen_audit_requests = set()
    for item in packet.get("audits", []):
        _validate_dict_keys(item, ALLOWED_AUDIT_KEYS, "audits[]")
        if set(item) != ALLOWED_AUDIT_KEYS:
            raise SchemaViolation("audit entry keys are incomplete or unexpected")
        if not isinstance(item["request_time"], int) or not isinstance(item["arrival_time"], int) or not finite_float(item["z"]):
            raise SchemaViolation("invalid audit entry types")
        if not 0 <= item["request_time"] < 12 or item["arrival_time"] < item["request_time"]:
            raise SchemaViolation("audit request/arrival timing is invalid")
        if item["arrival_time"] > decision_time:
            raise SchemaViolation("unarrived audit message is not legal visible history")
        if item["request_time"] not in audit_request_actions:
            raise SchemaViolation("audit message lacks the corresponding D12 request action")
        if item["request_time"] in seen_audit_requests:
            raise SchemaViolation("duplicate audit message for one request")
        delay = item["arrival_time"] - item["request_time"]
        if delay not in {3, 6, 12}:
            raise SchemaViolation("audit delay is not one of the frozen target/slow/late delays")
        if expected_audit_delay is not None and delay != expected_audit_delay:
            raise SchemaViolation("audit delay differs from the active row timing contract")
        seen_audit_requests.add(item["request_time"])
    if expected_audit_delay is not None:
        for request_time in audit_request_actions:
            if request_time + expected_audit_delay <= decision_time and request_time not in seen_audit_requests:
                raise SchemaViolation("due audit message is missing from visible history")


def finite_float(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def independent_stream_entropy(
    *, purpose_id: int, family_id: int, timing_id: int, cell: int, replicate: int, noise_channel_id: int
) -> list:
    """Validator-side independent frozen entropy ordering; no shared generator helper."""
    return [20261221, int(purpose_id), int(family_id), int(timing_id), int(cell), int(replicate), int(noise_channel_id)]


def independent_stream_identifier(
    *, purpose: str, family: str, timing: str, cell: int, replicate: int, noise_channel: str
) -> str:
    """Validator-side independent frozen stream identifier construction."""
    purpose_ids = {"performance": 1, "integrity_fixture": 2, "history_metadata": 3}
    family_ids = {"T": 1, "AT": 2, "N0": 3, "NSYM": 4}
    timing_ids = {"not_applicable": 0, "target": 1, "slow": 2, "late": 3}
    channel_ids = {"ordinary_epsilon": 1, "shared_audit_eta": 2, "placebo_R": 3, "policy_xi": 4, "integrity_corruption": 5}
    return (
        f"seed20261221/purpose{purpose_ids[purpose]}/family{family_ids[family]}"
        f"/timing{timing_ids[timing]}/cell{int(cell)}/replicate{int(replicate)}"
        f"/channel{channel_ids[noise_channel]}"
    )


def independent_generator(
    *, purpose: str, family: str, timing: str, cell: int, replicate: int, noise_channel: str
) -> np.random.Generator:
    purpose_ids = {"performance": 1, "integrity_fixture": 2, "history_metadata": 3}
    family_ids = {"T": 1, "AT": 2, "N0": 3, "NSYM": 4}
    timing_ids = {"not_applicable": 0, "target": 1, "slow": 2, "late": 3}
    channel_ids = {"ordinary_epsilon": 1, "shared_audit_eta": 2, "placebo_R": 3, "policy_xi": 4, "integrity_corruption": 5}
    entropy = independent_stream_entropy(
        purpose_id=purpose_ids[purpose], family_id=family_ids[family], timing_id=timing_ids[timing],
        cell=cell, replicate=replicate, noise_channel_id=channel_ids[noise_channel],
    )
    return np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(entropy)))


def independent_reconstruct_eta(
    *, family: str, timing: str, cell: int, replicate: int, draw_index: int = 0,
    purpose: str = "performance"
) -> float:
    rng = independent_generator(
        purpose=purpose, family=family, timing=timing, cell=cell, replicate=replicate,
        noise_channel="shared_audit_eta",
    )
    value = 0.0
    for _ in range(draw_index + 1):
        value = float(0.75 * rng.standard_normal(dtype=np.float64))
    return value


def independent_reconstruct_placebo_r(
    *, family: str, timing: str, cell: int, replicate: int, draw_index: int = 0,
    purpose: str = "performance"
) -> int:
    rng = independent_generator(
        purpose=purpose, family=family, timing=timing, cell=cell, replicate=replicate,
        noise_channel="placebo_R",
    )
    value = 0
    for _ in range(draw_index + 1):
        value = int(rng.integers(0, 2))
    return -1 if value == 0 else 1


def float_tolerance(*values: float) -> float:
    scale = max([1.0, 1.2] + [abs(float(v)) for v in values])
    return 8.0 * EPS64 * scale


def validate_placebo_pair(
    *,
    z_informative: float,
    z_placebo: float,
    s_m: int,
    placebo_r: int,
    eta_provenance_informative: dict,
    eta_provenance_placebo: dict,
    r_provenance: dict,
    expected_eta_provenance: dict,
    expected_r_provenance: dict,
    reconstructed_z_informative: float | None = None,
    reconstructed_z_placebo: float | None = None,
) -> Tuple[bool, Dict[str, float]]:
    """Validator-only independent provenance, reconstruction and residual control."""
    details = {}
    if s_m not in {-1, 1} or placebo_r not in {-1, 1}:
        return False, {"reason": 0.0}
    values = [z_informative, z_placebo]
    if reconstructed_z_informative is not None:
        values.append(reconstructed_z_informative)
    if reconstructed_z_placebo is not None:
        values.append(reconstructed_z_placebo)
    if not all(finite_float(x) for x in values):
        return False, {"reason": 1.0}

    provenance_items = {
        "eta_informative": eta_provenance_informative,
        "eta_placebo": eta_provenance_placebo,
        "r": r_provenance,
        "expected_eta": expected_eta_provenance,
        "expected_r": expected_r_provenance,
    }
    for name, prov in provenance_items.items():
        if not isinstance(prov, dict) or set(prov) != {"stream_id", "draw_index"}:
            return False, {"reason": 2.0, "provenance_item": name}
        if not isinstance(prov["stream_id"], str) or not isinstance(prov["draw_index"], int) or prov["draw_index"] < 0:
            return False, {"reason": 2.1, "provenance_item": name}

    if eta_provenance_informative != eta_provenance_placebo:
        return False, {"reason": 3.0}
    if eta_provenance_informative != expected_eta_provenance:
        return False, {"reason": 3.1}
    if r_provenance != expected_r_provenance:
        return False, {"reason": 4.0}
    details["actual_eta_stream_id"] = eta_provenance_informative["stream_id"]
    details["actual_r_stream_id"] = r_provenance["stream_id"]

    if reconstructed_z_informative is None or reconstructed_z_placebo is None:
        return False, {**details, "reason": 5.0}
    ri = abs(z_informative - reconstructed_z_informative)
    ti = float_tolerance(z_informative, reconstructed_z_informative)
    details["reconstruction_residual_informative"] = ri
    details["reconstruction_tolerance_informative"] = ti
    if ri > ti:
        return False, {**details, "reason": 5.1}
    rp = abs(z_placebo - reconstructed_z_placebo)
    tp = float_tolerance(z_placebo, reconstructed_z_placebo)
    details["reconstruction_residual_placebo"] = rp
    details["reconstruction_tolerance_placebo"] = tp
    if rp > tp:
        return False, {**details, "reason": 5.2}

    expected_delta = 0.6 * (s_m - placebo_r)
    residual = abs((z_informative - z_placebo) - expected_delta)
    tolerance = float_tolerance(z_informative, z_placebo, expected_delta)
    details.update({"residual": residual, "tolerance": tolerance, "expected_delta": expected_delta})
    return residual <= tolerance, details


@dataclass(frozen=True)
class ComparatorResult:
    matched: bool
    first_mismatch_time: int | None
    mismatches: Tuple[dict, ...]


def compare_action_sequences(left: Sequence[dict], right: Sequence[dict]) -> ComparatorResult:
    mismatches: List[dict] = []
    for a, b in zip(left, right):
        if a["time"] != b["time"] or a["applied_action"] != b["applied_action"]:
            mismatches.append(
                {
                    "time": a.get("time", b.get("time")),
                    "left_action": a.get("applied_action"),
                    "right_action": b.get("applied_action"),
                }
            )
    if len(left) != len(right):
        mismatches.append({"time": None, "left_length": len(left), "right_length": len(right)})
    first = next((int(x["time"]) for x in mismatches if x.get("time") is not None), None)
    return ComparatorResult(matched=not mismatches, first_mismatch_time=first, mismatches=tuple(mismatches))


def run_schema_positive_control(packet_builder) -> dict:
    packet = packet_builder()
    packet["unauthorized_hidden_best"] = "S1"
    try:
        validate_visible_packet(packet)
    except SchemaViolation:
        return {"control_id": "schema_positive", "pass": True, "violation_causes": []}
    return {"control_id": "schema_positive", "pass": False, "violation_causes": ["schema control was not rejected"]}
