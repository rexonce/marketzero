"""MZIB-1 cross-episode research-policy learning primitives.

Research-only synthetic benchmark code. This module does not authorize official
validation and makes no market, trading, or intelligence claims.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from marketzero.mzib import DEFAULT_BUDGET, HiddenLawWorld, fit_ridge, normalized_rmse, rmse
from marketzero.mzib02 import (
    BOOTSTRAP_DRAWS,
    CANDIDATE_COUNT,
    COMMITTEE_SIZE,
    COVERAGE_QUERIES,
    EVIDENCE_CAP_BYTES,
    ROLE_IDS as LOW_LEVEL_ROLE_IDS,
    STREAM_IDS as LOW_LEVEL_STREAM_IDS,
    TARGET_ARMS as MZIB02_TARGET_ARMS,
    VALIDATION_COUNT,
    CellContext,
    bytes_digest,
    canonical_digest,
    canonical_json,
    evaluate_episode,
    fixed_sequence,
    make_cell_worlds,
    run_fixed_path,
    run_selector_path,
    stream_material_digest,
    target_query_noise,
    validation_data,
    validation_digest,
)

PROTOCOL_VERSION = "MZIB1-CRPL-SCIENCE-v1.0"
PREREGISTRATION_SHA256 = "934ee415ea0cd2e7f684e35200ad2aa394251a18365f6d8cf037172220f0b5bb"
DEVELOPMENT_ROOT = "mzib1-crpl-development-root-v1"
BOOTSTRAP_ANALYSIS_SEED = 2026122101
VALIDATION_PROGRAMS = 64
DEVELOPMENT_PROGRAMS = 6
EPISODES_PER_PROGRAM = 96
TRIPLETS_PER_PROGRAM = 32
FINAL_QUARTER_START = 72
PRACTICAL_MARGIN = 0.005
EPSILON = 0.10

SIGNAL_FAMILIES = ("additive_sparse", "interaction_only", "regime_switch")
SEMANTIC_POLICIES = ("fixed_diversity", "geometry_only", "hybrid_original")
CONTROLLERS = ("uniform_random", "fixed_label0", "meta_epsilon", "sweep_then_greedy", "oracle_best_fixed")
PHASE_IDS = {"development": 1, "validation": 2}
PROGRAM_STREAM_IDS = {
    "family_order": 1,
    "policy_permutation": 2,
    "uniform_choices": 3,
    "epsilon_exploration": 4,
}


class InvalidEvidenceError(ValueError):
    pass


def program_stream_seed(root: str, phase: str | int, program: int, stream: str, index: int = 0) -> int:
    phase_id = PHASE_IDS[phase] if isinstance(phase, str) else int(phase)
    material = "|".join(
        [
            "mzib1-crpl-stream-v1",
            str(root),
            str(phase_id),
            str(int(program)),
            str(PROGRAM_STREAM_IDS[stream] if isinstance(stream, str) else int(stream)),
            str(int(index)),
        ]
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def program_rng(root: str, phase: str | int, program: int, stream: str, index: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(program_stream_seed(root, phase, program, stream, index)))


def family_schedule(root: str, phase: str, program: int) -> list[str]:
    families: list[str] = []
    for triplet in range(TRIPLETS_PER_PROGRAM):
        order = program_rng(root, phase, program, "family_order", triplet).permutation(3)
        families.extend(SIGNAL_FAMILIES[int(i)] for i in order)
    if len(families) != EPISODES_PER_PROGRAM:
        raise RuntimeError("family schedule length mismatch")
    return families


def policy_permutation(root: str, phase: str, program: int) -> np.ndarray:
    return np.asarray(program_rng(root, phase, program, "policy_permutation", 0).permutation(3), dtype=int)


def uniform_label_draw(root: str, phase: str, program: int, episode: int) -> int:
    return int(program_rng(root, phase, program, "uniform_choices", episode).integers(0, 3))


def epsilon_draws(root: str, phase: str, program: int, episode: int) -> tuple[float, int]:
    rng = program_rng(root, phase, program, "epsilon_exploration", episode)
    return float(rng.uniform()), int(rng.integers(0, 3))


def global_low_level_block(program: int, episode: int) -> int:
    return int(program) * EPISODES_PER_PROGRAM + int(episode)


def policy_metrics(world: HiddenLawWorld, path: Any, context: CellContext, validation_count: int = VALIDATION_COUNT) -> dict[str, float | None]:
    # Same final noisy/noiseless definitions as MZIB-0.2, without claim-confidence
    # or audit-curve computation because neither is an MZIB-1 endpoint.
    x_val, y_val, _ = validation_data(world, context, validation_count)
    x_train = np.asarray(path.x, dtype=float)
    y_train = np.asarray(path.y, dtype=float)
    model = fit_ridge(x_train, y_train)
    final_noisy = normalized_rmse(model, x_val, y_val)
    signal = np.asarray(world.signal(x_val), dtype=float)
    residual = np.asarray(model.predict(x_val) - signal, dtype=float)
    noiseless_un = rmse(residual)
    centered = signal - np.mean(signal)
    scale = rmse(centered)
    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(signal))))
    noiseless_norm = float(noiseless_un / scale) if scale > tolerance else None
    return {
        "final_noisy_nrmse": float(final_noisy),
        "noiseless_normalized_rmse": noiseless_norm,
        "noiseless_unnormalized_rmse": float(noiseless_un),
    }


@dataclass
class EpisodeCounterfactual:
    program: int
    episode: int
    family: str
    metrics: dict[str, dict[str, float | None]]
    coordinate_digests: dict[str, str]
    outcome_digests: dict[str, str]
    validation_digest: str
    stream_commitments: dict[str, str]
    wall_time_seconds: float
    step_records: dict[str, list[dict[str, Any]]] | None = None


def episode_stream_commitments(context: CellContext) -> dict[str, str]:
    def digest(role: str, stream: str, query_index: int = 0) -> str:
        return stream_material_digest(context.root, context.phase, context.block, context.family, role, stream, query_index)

    return {
        "target_world_latent": digest("target", "world_latent"),
        "target_query_noise": digest("target", "target_query_noise"),
        "fixed_design": digest("design", "fixed_design"),
        "validation_inputs": digest("validation", "validation_inputs"),
        "validation_noise": digest("validation", "validation_noise"),
    }


def run_episode_counterfactual(
    root: str,
    phase: str,
    program: int,
    episode: int,
    family: str,
    budget: int = DEFAULT_BUDGET,
    validation_count: int = VALIDATION_COUNT,
    target_world_override: HiddenLawWorld | None = None,
    target_noise_override: np.ndarray | None = None,
    validation_count_override: int | None = None,
    include_step_records: bool = False,
) -> EpisodeCounterfactual:
    start = time.perf_counter()
    context = CellContext(root, phase, global_low_level_block(program, episode), family)
    target_world, _ = make_cell_worlds(context)
    if target_world_override is not None:
        target_world = target_world_override
    fixed = fixed_sequence(context, budget)
    noise = np.asarray(target_noise_override if target_noise_override is not None else target_query_noise(context, budget), dtype=float)
    if len(noise) != int(budget):
        raise ValueError("target noise stream length mismatch")
    paths = {
        "fixed_diversity": run_fixed_path(target_world, context, fixed, noise, budget),
        "geometry_only": run_selector_path(target_world, context, fixed, noise, budget, "geometry_only", "target"),
        "hybrid_original": run_selector_path(target_world, context, fixed, noise, budget, "hybrid_original", "target"),
    }
    vc = int(validation_count_override if validation_count_override is not None else validation_count)
    metrics = {policy: policy_metrics(target_world, path, context, vc) for policy, path in paths.items()}
    return EpisodeCounterfactual(
        program=int(program),
        episode=int(episode),
        family=family,
        metrics=metrics,
        coordinate_digests={policy: path.coordinate_digest for policy, path in paths.items()},
        outcome_digests={policy: canonical_digest(np.asarray(path.y).round(15).tolist()) for policy, path in paths.items()},
        validation_digest=validation_digest(context, vc),
        stream_commitments=episode_stream_commitments(context),
        wall_time_seconds=float(time.perf_counter() - start),
        step_records={policy: [dict(step) for step in path.steps] for policy, path in paths.items()} if include_step_records else None,
    )


def counterfactual_records(result: EpisodeCounterfactual) -> list[dict[str, Any]]:
    rows = []
    for policy in SEMANTIC_POLICIES:
        row = {
            "record_type": "policy_outcome",
            "protocol_version": PROTOCOL_VERSION,
            "program": result.program,
            "episode": result.episode,
            "family": result.family,
            "semantic_policy": policy,
            "validation_digest": result.validation_digest,
            "stream_commitments": result.stream_commitments,
            "coordinate_digest": result.coordinate_digests[policy],
            "outcome_digest": result.outcome_digests[policy],
        }
        row.update(result.metrics[policy])
        rows.append(row)
    return rows


def policy_step_records(result: EpisodeCounterfactual) -> list[dict[str, Any]]:
    if result.step_records is None:
        return []
    rows = []
    for policy in SEMANTIC_POLICIES:
        for step in result.step_records[policy]:
            rows.append({
                "record_type": "policy_step",
                "protocol_version": PROTOCOL_VERSION,
                "program": result.program,
                "episode": result.episode,
                "family": result.family,
                "semantic_policy": policy,
                "query_index": int(step["query_index"]),
                "coordinate": step["coordinate"],
                "outcome": step["outcome"],
                "noise_draw": step["noise_draw"],
                "selection_source": step["selection_source"],
                "selected_candidate_index": step.get("selected_candidate_index"),
                "candidate_digest": step.get("candidate_digest"),
                "committee_digest": step.get("committee_digest"),
                "candidate_stream_digest": step.get("candidate_stream_digest"),
                "committee_stream_digest": step.get("committee_stream_digest"),
                "selector_input_digest": step.get("selector_input_digest"),
                "coordinate_digest": canonical_digest(np.asarray(step["coordinate"], dtype=float).round(15).tolist()),
            })
    return rows


def controller_stream_commitments(root: str, phase: str, program: int) -> dict[str, str]:
    streams = evaluator_controller_streams(root, phase, program)
    return {
        "uniform_choices_digest": canonical_digest(streams["uniform"]),
        "epsilon_exploration_digest": canonical_digest(streams["epsilon"]),
    }


def crpl_stream_manifest() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "low_level_streams": "exact MZIB-0.2 stream derivation; root/phase/block are MZIB-1 values and block=program*96+episode",
        "program_material_template": "mzib1-crpl-stream-v1|{root}|{phase_id}|{program}|{stream_id}|{index}",
        "material_encoding": "UTF-8",
        "hash_algorithm": "SHA256",
        "seed_endianness": "little",
        "seed_bytes": 8,
        "generator": "numpy.random.Generator(numpy.random.PCG64(seed))",
        "phase_ids": dict(PHASE_IDS),
        "program_stream_ids": dict(PROGRAM_STREAM_IDS),
        "low_level_role_ids": dict(LOW_LEVEL_ROLE_IDS),
        "low_level_stream_ids": dict(LOW_LEVEL_STREAM_IDS),
    }


class MetaEpsilonController:
    name = "meta_epsilon"

    def __init__(self) -> None:
        self.counts = np.zeros(3, dtype=int)
        self.sums = np.zeros(3, dtype=float)

    def choose(self, episode: int, exploration: tuple[float, int] | None) -> tuple[int, bool]:
        if int(episode) < 3:
            return int(episode), False
        if exploration is None:
            raise ValueError("exploration draw required after initial sweep")
        u, random_label = exploration
        if u < EPSILON:
            return int(random_label), True
        means = self.sums / np.maximum(self.counts, 1)
        return int(np.argmax(means)), False

    def observe(self, label: int, reward: float) -> None:
        self.counts[int(label)] += 1
        self.sums[int(label)] += float(reward)


class SweepThenGreedyController:
    name = "sweep_then_greedy"

    def __init__(self) -> None:
        self.counts = np.zeros(3, dtype=int)
        self.sums = np.zeros(3, dtype=float)

    def choose(self, episode: int) -> int:
        if int(episode) < 3:
            return int(episode)
        means = self.sums / np.maximum(self.counts, 1)
        return int(np.argmax(means))

    def observe(self, label: int, reward: float) -> None:
        self.counts[int(label)] += 1
        self.sums[int(label)] += float(reward)


def evaluator_controller_streams(root: str, phase: str, program: int) -> dict[str, list[Any]]:
    """Generate evaluator-side controller randomness without exposing root material."""
    return {
        "uniform": [uniform_label_draw(root, phase, program, episode) for episode in range(EPISODES_PER_PROGRAM)],
        "epsilon": [epsilon_draws(root, phase, program, episode) if episode >= 3 else None for episode in range(EPISODES_PER_PROGRAM)],
    }


def simulate_controller(
    controller_name: str,
    counterfactuals: list[EpisodeCounterfactual],
    permutation: np.ndarray,
    oracle_policy: str,
    uniform_draws: list[int] | None = None,
    epsilon_stream: list[tuple[float, int] | None] | None = None,
) -> list[dict[str, Any]]:
    if controller_name not in CONTROLLERS:
        raise ValueError(f"unknown controller: {controller_name}")
    ordered = sorted(counterfactuals, key=lambda item: item.episode)
    if len(ordered) != EPISODES_PER_PROGRAM:
        raise ValueError("each program requires exactly 96 counterfactual episodes")
    perm = np.asarray(permutation, dtype=int)
    inverse = {int(policy_index): label for label, policy_index in enumerate(perm)}
    oracle_label = inverse[SEMANTIC_POLICIES.index(oracle_policy)]
    programs = {int(item.program) for item in ordered}
    if len(programs) != 1:
        raise ValueError("counterfactuals must belong to exactly one program")
    program = programs.pop()
    learner = MetaEpsilonController() if controller_name == "meta_epsilon" else (SweepThenGreedyController() if controller_name == "sweep_then_greedy" else None)
    rows = []
    for cf in ordered:
        episode = int(cf.episode)
        exploration = None
        if controller_name == "uniform_random":
            if uniform_draws is None or len(uniform_draws) != EPISODES_PER_PROGRAM:
                raise ValueError("uniform controller requires 96 evaluator-generated label draws")
            label = int(uniform_draws[episode])
            explored = True
        elif controller_name == "fixed_label0":
            label = 0
            explored = False
        elif controller_name == "sweep_then_greedy":
            label = learner.choose(episode)
            explored = False
        elif controller_name == "oracle_best_fixed":
            label = int(oracle_label)
            explored = False
        else:
            if epsilon_stream is None or len(epsilon_stream) != EPISODES_PER_PROGRAM:
                raise ValueError("meta controller requires 96 evaluator-generated exploration slots")
            exploration = epsilon_stream[episode]
            label, explored = learner.choose(episode, exploration)
        semantic_policy = SEMANTIC_POLICIES[int(perm[label])]
        error = float(cf.metrics[semantic_policy]["final_noisy_nrmse"])
        reward = -error
        if learner is not None:
            learner.observe(label, reward)
        rows.append({
            "record_type": "controller_step",
            "protocol_version": PROTOCOL_VERSION,
            "controller": controller_name,
            "program": int(program),
            "episode": episode,
            "label": int(label),
            "semantic_policy": semantic_policy,
            "error": error,
            "reward": float(reward),
            "explored": bool(explored),
            "oracle_label": int(oracle_label),
        })
    return rows


def permutation_commitment(permutation: np.ndarray) -> str:
    return canonical_digest(np.asarray(permutation, dtype=int).tolist())


def schedule_commitment(schedule: list[str]) -> str:
    return canonical_digest(list(schedule))


def select_oracle_policy(policy_rows: list[dict[str, Any]]) -> tuple[str, dict[str, float]]:
    means = {}
    for policy in SEMANTIC_POLICIES:
        vals = sorted(
            (float(r["final_noisy_nrmse"]) for r in policy_rows if r["semantic_policy"] == policy),
            reverse=True,
        )
        if not vals:
            raise InvalidEvidenceError(f"missing policy rows for {policy}")
        means[policy] = math.fsum(vals) / len(vals)
    return min(SEMANTIC_POLICIES, key=lambda p: (means[p], SEMANTIC_POLICIES.index(p))), means


def analyze_crpl(
    policy_rows: list[dict[str, Any]],
    controller_rows: list[dict[str, Any]],
    programs: int = VALIDATION_PROGRAMS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    if int(programs) != VALIDATION_PROGRAMS:
        raise ValueError("confirmatory analysis is defined only for 64 validation programs")
    expected_policy_rows = programs * EPISODES_PER_PROGRAM * len(SEMANTIC_POLICIES)
    expected_controller_rows = programs * EPISODES_PER_PROGRAM * len(CONTROLLERS)
    if len(policy_rows) != expected_policy_rows:
        raise InvalidEvidenceError(f"expected {expected_policy_rows} policy rows, got {len(policy_rows)}")
    if len(controller_rows) != expected_controller_rows:
        raise InvalidEvidenceError(f"expected {expected_controller_rows} controller rows, got {len(controller_rows)}")

    oracle_policy, semantic_mean = select_oracle_policy(policy_rows)

    for program in range(programs):
        meta_rows = sorted((r for r in controller_rows if r["controller"] == "meta_epsilon" and r["program"] == program), key=lambda r: r["episode"])
        fixed_rows = sorted((r for r in controller_rows if r["controller"] == "fixed_label0" and r["program"] == program), key=lambda r: r["episode"])
        sweep_rows = sorted((r for r in controller_rows if r["controller"] == "sweep_then_greedy" and r["program"] == program), key=lambda r: r["episode"])
        oracle_rows = sorted((r for r in controller_rows if r["controller"] == "oracle_best_fixed" and r["program"] == program), key=lambda r: r["episode"])
        if [int(r["label"]) for r in meta_rows[:3]] != [0, 1, 2]:
            raise InvalidEvidenceError(f"meta_epsilon initial sweep violated in program {program}")
        if [int(r["label"]) for r in sweep_rows[:3]] != [0, 1, 2]:
            raise InvalidEvidenceError(f"sweep_then_greedy initial sweep violated in program {program}")
        if any(int(r["label"]) != 0 for r in fixed_rows):
            raise InvalidEvidenceError(f"fixed_label0 violated in program {program}")
        if any(r["semantic_policy"] != oracle_policy for r in oracle_rows):
            raise InvalidEvidenceError(f"oracle_best_fixed does not match computed oracle in program {program}")

    def error_sum(controller: str, program: int) -> tuple[float, float]:
        rows = [r for r in controller_rows if r["controller"] == controller and r["program"] == program]
        final = [float(r["error"]) for r in rows if int(r["episode"]) >= FINAL_QUARTER_START]
        allrows = [float(r["error"]) for r in rows]
        if len(final) != EPISODES_PER_PROGRAM - FINAL_QUARTER_START or len(allrows) != EPISODES_PER_PROGRAM:
            raise InvalidEvidenceError(f"incomplete controller rows for {controller} program {program}")
        return float(np.mean(final)), float(np.mean(allrows))

    final_errors = {c: np.zeros(programs, dtype=float) for c in CONTROLLERS}
    cumulative_mean_errors = {c: np.zeros(programs, dtype=float) for c in CONTROLLERS}
    for c in CONTROLLERS:
        for program in range(programs):
            final_errors[c][program], cumulative_mean_errors[c][program] = error_sum(c, program)

    d_values = final_errors["uniform_random"] - final_errors["meta_epsilon"]
    sweep_values = final_errors["sweep_then_greedy"] - final_errors["meta_epsilon"]
    sweep_cumulative_values = cumulative_mean_errors["sweep_then_greedy"] - cumulative_mean_errors["meta_epsilon"]
    gap_values = final_errors["meta_epsilon"] - final_errors["oracle_best_fixed"]
    oracle_cumulative = cumulative_mean_errors["oracle_best_fixed"]
    cumulative_regret = {c: cumulative_mean_errors[c] - oracle_cumulative for c in CONTROLLERS}

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_ANALYSIS_SEED))
    boot = rng.integers(0, programs, size=(int(bootstrap_draws), programs), dtype=np.int64)

    def interval(values: np.ndarray) -> dict[str, Any]:
        samples = np.asarray(values[boot].mean(axis=1), dtype=np.float64)
        lower, upper = np.quantile(samples, [0.025, 0.975], method="linear")
        return {"mean": float(np.mean(values)), "lower": float(lower), "upper": float(upper)}

    d = interval(d_values)
    sweep_comparison = interval(sweep_values)
    sweep_cumulative_comparison = interval(sweep_cumulative_values)
    gap = interval(gap_values)
    if d["lower"] > PRACTICAL_MARGIN:
        primary = "PASS"
    elif d["upper"] < PRACTICAL_MARGIN:
        primary = "FAIL"
    else:
        primary = "INCONCLUSIVE"
    if primary == "PASS":
        ceiling = "NEAR_CEILING" if gap["upper"] < PRACTICAL_MARGIN else "INCONCLUSIVE"
    else:
        ceiling = "NOT_TESTED_CONFIRMATORILY"

    oracle_index = SEMANTIC_POLICIES.index(oracle_policy)
    best_pick_fraction = {}
    for controller in CONTROLLERS:
        vals = []
        for program in range(programs):
            rows = [r for r in controller_rows if r["controller"] == controller and r["program"] == program and int(r["episode"]) >= FINAL_QUARTER_START]
            vals.append(float(np.mean([int(r["semantic_policy"] == oracle_policy) for r in rows])))
        best_pick_fraction[controller] = float(np.mean(vals))

    fixed_policy_final = {}
    for policy in SEMANTIC_POLICIES:
        vals = []
        for program in range(programs):
            rows = [r for r in policy_rows if r["program"] == program and r["semantic_policy"] == policy]
            vals.append(float(np.mean([float(r["final_noisy_nrmse"]) for r in rows if int(r["episode"]) >= FINAL_QUARTER_START])))
        fixed_policy_final[policy] = float(np.mean(vals))

    policy_lookup = {(int(r["program"]), int(r["episode"]), r["semantic_policy"]): r for r in policy_rows}
    noiseless_final_controller = {}
    family_controller_final: dict[str, dict[str, list[float]]] = {}
    for controller in CONTROLLERS:
        noiseless_vals = []
        for row in controller_rows:
            if row["controller"] != controller or int(row["episode"]) < FINAL_QUARTER_START:
                continue
            base = policy_lookup[(int(row["program"]), int(row["episode"]), row["semantic_policy"])]
            value = base.get("noiseless_normalized_rmse")
            if value is not None:
                noiseless_vals.append(float(value))
            family = base["family"]
            family_controller_final.setdefault(family, {}).setdefault(controller, []).append(float(row["error"]))
        noiseless_final_controller[controller] = float(np.mean(noiseless_vals)) if noiseless_vals else None

    regret_by_quartile = {}
    quartiles = [(0, 24), (24, 48), (48, 72), (72, 96)]
    for controller in CONTROLLERS:
        regret_by_quartile[controller] = {}
        for start, end in quartiles:
            diffs = []
            for program in range(programs):
                rows = [r for r in controller_rows if r["controller"] == controller and r["program"] == program and start <= int(r["episode"]) < end]
                oracle_rows = [r for r in controller_rows if r["controller"] == "oracle_best_fixed" and r["program"] == program and start <= int(r["episode"]) < end]
                diffs.append(float(np.mean([r["error"] for r in rows]) - np.mean([r["error"] for r in oracle_rows])))
            regret_by_quartile[controller][f"episodes_{start}_{end - 1}"] = float(np.mean(diffs))

    family_policy_mean = {}
    for family in sorted({r["family"] for r in policy_rows}):
        family_policy_mean[family] = {}
        for policy in SEMANTIC_POLICIES:
            vals = [float(r["final_noisy_nrmse"]) for r in policy_rows if r["family"] == family and r["semantic_policy"] == policy]
            family_policy_mean[family][policy] = float(np.mean(vals))
    family_controller_final_mean = {
        family: {controller: float(np.mean(vals)) for controller, vals in controllers.items()}
        for family, controllers in family_controller_final.items()
    }

    return {
        "decisions": {"primary_learning_advantage": primary, "ceiling_gap": ceiling},
        "contrasts": {
            "uniform_minus_meta_final_quarter": d,
            "sweep_greedy_minus_meta_final_quarter_descriptive": sweep_comparison,
            "sweep_greedy_minus_meta_cumulative_descriptive": sweep_cumulative_comparison,
            "meta_minus_oracle_final_quarter": gap,
        },
        "oracle_policy": oracle_policy,
        "oracle_semantic_mean_error": semantic_mean[oracle_policy],
        "semantic_mean_error": semantic_mean,
        "final_quarter_controller_error": {c: float(np.mean(final_errors[c])) for c in CONTROLLERS},
        "cumulative_mean_regret": {c: float(np.mean(cumulative_regret[c])) for c in CONTROLLERS},
        "oracle_best_pick_fraction_final_quarter": best_pick_fraction,
        "fixed_policy_final_quarter_error": fixed_policy_final,
        "noiseless_final_quarter_controller_error": noiseless_final_controller,
        "regret_by_quartile": regret_by_quartile,
        "family_policy_mean_error": family_policy_mean,
        "family_controller_final_quarter_mean_error": family_controller_final_mean,
        "bootstrap": {
            "seed": BOOTSTRAP_ANALYSIS_SEED,
            "draws": int(bootstrap_draws),
            "shape": [int(bootstrap_draws), int(programs)],
            "matrix_sha256": bytes_digest(boot.tobytes()),
            "quantile_method": "linear",
            "quantiles": [0.025, 0.975],
        },
    }


def validate_crpl_records(records: list[dict[str, Any]]) -> None:
    permutations: dict[int, list[int]] = {}
    for index, record in enumerate(records):
        if record.get("record_type") != "program_reference":
            continue
        program = record.get("program")
        if not isinstance(program, int) or program in permutations:
            raise InvalidEvidenceError(f"record {index}: duplicate or invalid program_reference")
        permutation = record.get("policy_permutation")
        if sorted(permutation or []) != [0, 1, 2]:
            raise InvalidEvidenceError(f"record {index}: invalid policy permutation")
        for field in ("family_schedule", "schedule_digest", "policy_permutation_digest", "uniform_choices", "epsilon_exploration", "controller_stream_commitments"):
            if field not in record:
                raise InvalidEvidenceError(f"record {index}: program_reference missing {field}")
        if len(record["family_schedule"]) != EPISODES_PER_PROGRAM:
            raise InvalidEvidenceError(f"record {index}: invalid family schedule length")
        if schedule_commitment(record["family_schedule"]) != record["schedule_digest"]:
            raise InvalidEvidenceError(f"record {index}: family schedule commitment mismatch")
        if permutation_commitment(np.asarray(permutation, dtype=int)) != record["policy_permutation_digest"]:
            raise InvalidEvidenceError(f"record {index}: policy permutation commitment mismatch")
        commitments = record["controller_stream_commitments"]
        if canonical_digest(record["uniform_choices"]) != commitments.get("uniform_choices_digest"):
            raise InvalidEvidenceError(f"record {index}: uniform choices commitment mismatch")
        if canonical_digest(record["epsilon_exploration"]) != commitments.get("epsilon_exploration_digest"):
            raise InvalidEvidenceError(f"record {index}: epsilon exploration commitment mismatch")
        permutations[program] = [int(x) for x in permutation]

    seen = set()
    step_counts: dict[int, int] = {}
    for index, record in enumerate(records):
        kind = record.get("record_type")
        if kind == "policy_outcome":
            key = (kind, record.get("program"), record.get("episode"), record.get("semantic_policy"))
            required = ["final_noisy_nrmse", "noiseless_unnormalized_rmse", "coordinate_digest", "outcome_digest", "validation_digest"]
        elif kind == "controller_step":
            key = (kind, record.get("controller"), record.get("program"), record.get("episode"))
            required = ["label", "semantic_policy", "error", "reward"]
        elif kind == "policy_step":
            key = (kind, record.get("program"), record.get("episode"), record.get("semantic_policy"), record.get("query_index"))
            required = ["coordinate", "outcome", "noise_draw", "selection_source", "selector_input_digest", "coordinate_digest"]
        elif kind in {"metadata", "integrity", "program_reference"}:
            continue
        else:
            raise InvalidEvidenceError(f"record {index}: unknown record_type {kind}")
        if key in seen:
            raise InvalidEvidenceError(f"record {index}: duplicate {key}")
        seen.add(key)
        missing = [field for field in required if field not in record]
        if missing:
            raise InvalidEvidenceError(f"record {index}: missing {missing}")
        if kind == "policy_outcome":
            if record.get("semantic_policy") not in SEMANTIC_POLICIES or record.get("family") not in SIGNAL_FAMILIES:
                raise InvalidEvidenceError(f"record {index}: invalid policy or family")
            if not math.isfinite(float(record["final_noisy_nrmse"])) or float(record["final_noisy_nrmse"]) < 0:
                raise InvalidEvidenceError(f"record {index}: invalid final noisy nrmse")
        elif kind == "controller_step":
            program = int(record["program"])
            label = int(record["label"])
            if program in permutations and not 0 <= label < 3:
                raise InvalidEvidenceError(f"record {index}: invalid controller label")
            if program in permutations and record["semantic_policy"] != SEMANTIC_POLICIES[permutations[program][label]]:
                raise InvalidEvidenceError(f"record {index}: semantic label mapping violation")
            if float(record["reward"]) != -float(record["error"]):
                raise InvalidEvidenceError(f"record {index}: reward is not negative error")
        elif kind == "policy_step":
            digest = canonical_digest(np.asarray(record["coordinate"], dtype=float).round(15).tolist())
            if digest != record["coordinate_digest"]:
                raise InvalidEvidenceError(f"record {index}: coordinate digest mismatch")
            if not 0 <= int(record["query_index"]) < 48 or np.asarray(record["coordinate"], dtype=float).shape != (4,):
                raise InvalidEvidenceError(f"record {index}: invalid audit step query or coordinate")
            program = int(record["program"])
            step_counts[program] = step_counts.get(program, 0) + 1
    for program, count in step_counts.items():
        expected = EPISODES_PER_PROGRAM * len(SEMANTIC_POLICIES) * 48
        if count != expected:
            raise InvalidEvidenceError(f"program {program}: expected {expected} audit step rows, got {count}")


def make_integrity_record(phase: str, checks: dict[str, bool], scope: str) -> dict[str, Any]:
    return {
        "record_type": "integrity",
        "protocol_version": PROTOCOL_VERSION,
        "phase": phase,
        "integrity_scope": scope,
        "checks": dict(checks),
        "all_integrity_checks_pass": bool(all(checks.values())),
    }


def serialize_crpl_evidence(records: list[dict[str, Any]], metadata: dict[str, Any]) -> tuple[bytes, bytes, dict[str, Any]]:
    validate_crpl_records(records)
    payload_records = [{"record_type": "metadata", **metadata}] + records
    raw = ("\n".join(canonical_json(record) for record in payload_records) + "\n").encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    info = {
        "raw_bytes": len(raw),
        "compressed_bytes": len(compressed),
        "raw_sha256": bytes_digest(raw),
        "compressed_sha256": bytes_digest(compressed),
        "within_validation_cap": bool(len(compressed) <= EVIDENCE_CAP_BYTES),
    }
    return raw, compressed, info


def write_crpl_evidence(records: list[dict[str, Any]], path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite evidence bundle: {path}")
    _, compressed, info = serialize_crpl_evidence(records, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_bytes(compressed)
        try:
            os.link(temp_path, path)
        except FileExistsError as exc:
            raise FileExistsError(f"refusing to overwrite evidence bundle: {path}") from exc
    finally:
        temp_path.unlink(missing_ok=True)
    return {"path": str(path), **info}


def source_file_digests() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parent.parent
    relative_paths = [
        "marketzero/mzib.py",
        "marketzero/mzib02.py",
        "marketzero/mzib1.py",
        "scripts/check_mzib1_development.py",
        "scripts/run_mzib1_validation.py",
        "tests/test_mzib1.py",
        "docs/mzib1_cross_episode_preregistration.md",
    ]
    return {relative: bytes_digest((repo_root / relative).read_bytes()) if (repo_root / relative).exists() else "MISSING" for relative in relative_paths}


def environment_metadata() -> dict[str, Any]:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        revision = "UNKNOWN"
    try:
        import scipy

        scipy_version = scipy.__version__
    except Exception:
        scipy_version = "UNAVAILABLE"
    import numpy as np

    return {
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "platform": platform.platform(),
        "machine": platform.node(),
        "cpu_count": os.cpu_count(),
        "git_revision": revision,
        "source_file_sha256": source_file_digests(),
    }
