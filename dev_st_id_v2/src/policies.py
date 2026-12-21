"""Frozen deterministic policies.  Policies receive only visible packets."""

from __future__ import annotations

from typing import Dict, Tuple

from environment import TIE_ORDER

POLICY_NAMES = (
    "audit1_then_commit",
    "fixed_S1",
    "pair_abs12_structure_aware",
    "geometric3_diagnostic",
)


def _feedback_by_action(packet: dict) -> Dict[Tuple[int, str], float]:
    return {
        (int(x["action_time"]), x["action"]): float(x["value"])
        for x in packet.get("feedback", [])
    }


def _first_arrived_audit(packet: dict):
    audits = sorted(packet.get("audits", []), key=lambda x: (x["arrival_time"], x["request_time"]))
    return audits[0] if audits else None


def audit1_then_commit(packet: dict) -> str:
    t = int(packet["decision_time"])
    if t == 0:
        return "D12"
    audit = _first_arrived_audit(packet)
    if audit is None:
        return "S1"
    return "S1" if float(audit["z"]) >= 0.0 else "S2"


def fixed_s1(packet: dict) -> str:
    return "S1"


def pair_abs12_structure_aware(packet: dict) -> str:
    t = int(packet["decision_time"])
    if t == 0:
        return "S1"
    if t == 1:
        return "S2"
    fb = _feedback_by_action(packet)
    x = fb.get((0, "S1"))
    y = fb.get((1, "S2"))
    if x is None or y is None or abs(x) == abs(y):
        return "S1"
    return "S1" if abs(x) > abs(y) else "S2"


def geometric3_diagnostic(packet: dict) -> str:
    t = int(packet["decision_time"])
    if t == 0:
        return "S1"
    if t == 1:
        return "S2"
    if t == 2:
        return "S3"

    fb = _feedback_by_action(packet)
    vals = {
        "S1": fb.get((0, "S1")),
        "S2": fb.get((1, "S2")),
        "S3": fb.get((2, "S3")),
    }
    if any(v is None for v in vals.values()):
        return "S1"

    pair_order = (("S1", "S2", "S3"), ("S1", "S3", "S2"), ("S2", "S3", "S1"))
    distances = [
        (abs(vals[a] - vals[b]), idx, a, b, third)
        for idx, (a, b, third) in enumerate(pair_order)
    ]
    _, _, a, b, third = min(distances, key=lambda x: (x[0], x[1]))
    da = abs(vals[a] - vals[third])
    db = abs(vals[b] - vals[third])
    if da == db:
        return a if TIE_ORDER.index(a) < TIE_ORDER.index(b) else b
    return a if da > db else b


def choose_action(policy_name: str, packet: dict) -> str:
    if policy_name == "audit1_then_commit":
        return audit1_then_commit(packet)
    if policy_name == "fixed_S1":
        return fixed_s1(packet)
    if policy_name == "pair_abs12_structure_aware":
        return pair_abs12_structure_aware(packet)
    if policy_name == "geometric3_diagnostic":
        return geometric3_diagnostic(packet)
    raise ValueError(f"unknown policy {policy_name}")
