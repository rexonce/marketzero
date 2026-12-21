"""Negative performance-provenance tests; separated because reconstruction uses performance streams."""

import pytest

from evaluator import placebo_provenance_record
from harness import ActionRecord, AuditMessage, EpisodeResult

pytestmark = pytest.mark.performance_noise


def episode(row_id, arm, audits=()):
    return EpisodeResult(
        row_id=row_id,
        block_id=0,
        cell_id=1,
        arm=arm,
        policy="audit1_then_commit",
        actions=(ActionRecord(0, "D12", "D12", -0.05),),
        feedback=(),
        audits=tuple(audits),
        visible_history=(),
        utility=0.0,
        noise_provenance={},
        hidden_cell_id="fixture",
    )


def audit(stream_suffix):
    return AuditMessage(
        request_time=0,
        arrival_time=3,
        z=0.0,
        audit_channel="informative",
        eta_stream_id="seed20261221/purpose1/family2/timing1/cell1/replicate0/channel2",
        eta_draw_index=0,
        r_stream_id="seed20261221/purpose1/family2/timing1/cell1/replicate0/channel3" if stream_suffix == "r" else None,
        r_draw_index=0 if stream_suffix == "r" else None,
    )


def test_missing_placebo_message_is_a_provenance_failure_not_a_skip():
    row = {"row_id": "AT_TARGET_AUDIT1", "family": "AT", "timing": "target"}
    record = placebo_provenance_record(
        row_id=row["row_id"], family="AT", timing="target", cell=("V", -0.3), cid=1, block=0,
        informative=episode(row["row_id"], "informative", [audit("eta")]),
        placebo=episode(row["row_id"], "placebo", []),
    )
    assert not record["pass"]
    assert record["details"]["reason"] == "missing_or_duplicate_audit_message"
