"""MZIB-0.2 controlled feedback-ablation experiment primitives.

Research-only synthetic benchmark code. Official validation is not authorized by
this module; development fixtures use the public development root only.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from marketzero.mzib import (
    CLAIM_CONFIDENCE,
    DEFAULT_BUDGET,
    INPUT_DIM,
    RIDGE_LAMBDA,
    TARGET_NORMALIZED_RMSE,
    WORLD_FAMILIES,
    HiddenLawWorld,
    basis_matrix,
    cross_validated_confidence,
    fit_ridge,
    make_world,
    normalized_rmse,
    rmse,
)

PROTOCOL_VERSION = "MZIB02-SCIENCE-v1.2"
PREREGISTRATION_SHA256 = "566b03e1d8281845893adb7700daeff0c0db61a2ac498adadc4317bb2a7adfef"
DEVELOPMENT_ROOT = "mzib02-development-root-v1"
BOOTSTRAP_ANALYSIS_SEED = 2026122002
BOOTSTRAP_DRAWS = 20_000
VALIDATION_BLOCKS = 144
DEVELOPMENT_BLOCKS = 12
CANDIDATE_COUNT = 256
COMMITTEE_SIZE = 5
COVERAGE_QUERIES = 12
VALIDATION_COUNT = 512
PRACTICAL_MARGIN = 0.005
EVIDENCE_CAP_BYTES = 104_857_600

FAMILY_INDEX = {family: index for index, family in enumerate(WORLD_FAMILIES)}
TARGET_ARMS = ("fixed_diversity", "geometry_only", "hybrid_original", "ghost_replay")
SIGNAL_FAMILIES = ("additive_sparse", "interaction_only", "regime_switch")

PHASE_IDS = {"development": 1, "validation": 2}
ROLE_IDS = {"target": 1, "donor": 2, "design": 3, "validation": 4, "analysis": 5}
STREAM_IDS = {
    "world_latent": 1,
    "target_query_noise": 2,
    "donor_query_noise": 3,
    "fixed_design": 4,
    "validation_inputs": 5,
    "validation_noise": 6,
    "candidate_pool": 7,
    "committee_indices": 8,
}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def bytes_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stream_seed(root: str, phase: str | int, block: int, family: str, role: str, stream: str, query_index: int = 0) -> int:
    phase_id = PHASE_IDS[phase] if isinstance(phase, str) else int(phase)
    material = "|".join(
        [
            "mzib02-stream-v1",
            str(root),
            str(phase_id),
            str(int(block)),
            str(FAMILY_INDEX[family]),
            str(ROLE_IDS[role]),
            str(STREAM_IDS[stream]),
            str(int(query_index)),
        ]
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def stream_manifest() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "material_template": "mzib02-stream-v1|{root}|{phase_id}|{block}|{family_index}|{role_id}|{stream_id}|{query_index}",
        "material_encoding": "UTF-8",
        "hash_algorithm": "SHA256",
        "seed_rule": "little-endian unsigned uint64 formed from the first 8 bytes of SHA256(UTF-8(material))",
        "family_index": FAMILY_INDEX,
        "phase_ids": PHASE_IDS,
        "role_ids": ROLE_IDS,
        "stream_ids": STREAM_IDS,
        "candidate_count": CANDIDATE_COUNT,
        "committee_size": COMMITTEE_SIZE,
        "coverage_queries": COVERAGE_QUERIES,
    }


def stream_manifest_sha256() -> str:
    return canonical_digest(stream_manifest())


def root_text_commitment(root: str) -> str:
    return bytes_digest(str(root).encode("utf-8"))


def stream_material_digest(root: str, phase: str, block: int, family: str, role: str, stream: str, query_index: int = 0) -> str:
    seed = stream_seed(root, phase, block, family, role, stream, query_index)
    return canonical_digest({"root_digest": bytes_digest(str(root).encode()), "seed_digest": canonical_digest(seed), "phase": phase, "block": block, "family": family, "role": role, "stream": stream, "query_index": query_index})


def rng_for(root: str, phase: str, block: int, family: str, role: str, stream: str, query_index: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(stream_seed(root, phase, block, family, role, stream, query_index)))


@dataclass(frozen=True)
class CellContext:
    root: str
    phase: str
    block: int
    family: str

    def __post_init__(self) -> None:
        if self.phase not in PHASE_IDS:
            raise ValueError(f"unknown phase: {self.phase}")
        if self.family not in WORLD_FAMILIES:
            raise ValueError(f"unknown family: {self.family}")
        if int(self.block) < 0:
            raise ValueError("block must be nonnegative")
        if self.phase == "validation" and self.root == DEVELOPMENT_ROOT:
            raise ValueError("development root cannot be used for validation")


def make_cell_worlds(context: CellContext) -> tuple[HiddenLawWorld, HiddenLawWorld]:
    target_seed = stream_seed(context.root, context.phase, context.block, context.family, "target", "world_latent")
    donor_seed = stream_seed(context.root, context.phase, context.block, context.family, "donor", "world_latent")
    return make_world(context.family, target_seed), make_world(context.family, donor_seed)


def fixed_sequence(context: CellContext, budget: int = DEFAULT_BUDGET) -> np.ndarray:
    rng = rng_for(context.root, context.phase, context.block, context.family, "design", "fixed_design")
    pool = rng.uniform(-1.0, 1.0, (2048, INPUT_DIM))
    selected_indices = [int(rng.integers(len(pool)))]
    for _ in range(int(budget) - 1):
        selected_points = pool[np.asarray(selected_indices, dtype=int)]
        distances = np.min(np.linalg.norm(pool[:, None, :] - selected_points[None, :, :], axis=2), axis=1)
        distances[np.asarray(selected_indices, dtype=int)] = -1.0
        selected_indices.append(int(np.argmax(distances)))
    return pool[np.asarray(selected_indices, dtype=int)][: int(budget)]


def target_query_noise(context: CellContext, budget: int = DEFAULT_BUDGET) -> np.ndarray:
    return rng_for(context.root, context.phase, context.block, context.family, "target", "target_query_noise").normal(0.0, 1.0, int(budget))


def donor_query_noise(context: CellContext, budget: int = DEFAULT_BUDGET) -> np.ndarray:
    return rng_for(context.root, context.phase, context.block, context.family, "donor", "donor_query_noise").normal(0.0, 1.0, int(budget))


def candidate_pool(context: CellContext, query_index: int) -> np.ndarray:
    if query_index < COVERAGE_QUERIES:
        raise ValueError("candidate pools are defined only after the shared prefix")
    return rng_for(context.root, context.phase, context.block, context.family, "design", "candidate_pool", query_index).uniform(-1.0, 1.0, (CANDIDATE_COUNT, INPUT_DIM))


def committee_indices(context: CellContext, query_index: int) -> np.ndarray:
    if query_index < COVERAGE_QUERIES:
        raise ValueError("committee indices are defined only after the shared prefix")
    n = int(query_index)
    return rng_for(context.root, context.phase, context.block, context.family, "design", "committee_indices", query_index).integers(0, n, size=(COMMITTEE_SIZE, n), dtype=np.int64)


def validation_data(world: HiddenLawWorld, context: CellContext, count: int = VALIDATION_COUNT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rng = rng_for(context.root, context.phase, context.block, context.family, "validation", "validation_inputs")
    noise_rng = rng_for(context.root, context.phase, context.block, context.family, "validation", "validation_noise")
    x = x_rng.uniform(-1.0, 1.0, (int(count), INPUT_DIM))
    noise = noise_rng.normal(0.0, 1.0, int(count))
    y = np.asarray([world.observe(row, noise_draw) for row, noise_draw in zip(x, noise)], dtype=float)
    return x, y, noise


def zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    scale = float(np.std(arr))
    if scale <= 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / scale


def posterior_variance(x_history: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    phi_hist = np.asarray(basis_matrix(x_history), dtype=float)
    penalty = np.eye(phi_hist.shape[1]) * RIDGE_LAMBDA
    penalty[0, 0] = 0.0
    precision = phi_hist.T @ phi_hist + penalty
    inverse = np.linalg.inv(precision)
    phi_candidates = np.asarray(basis_matrix(candidates), dtype=float)
    return np.sum((phi_candidates @ inverse) * phi_candidates, axis=1)


def geometry_choice(x_history: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, int, dict[str, list[float]]]:
    variance = posterior_variance(x_history, candidates)
    score = zscore(variance)
    index = int(np.argmax(score))
    return np.asarray(candidates[index], dtype=float), index, {"posterior_variance": variance.tolist(), "score": score.tolist()}


def hybrid_choice(x_history: np.ndarray, y_history: np.ndarray, candidates: np.ndarray, bootstrap_indices: np.ndarray) -> tuple[np.ndarray, int, dict[str, list[float]]]:
    post = posterior_variance(x_history, candidates)
    x_arr = np.asarray(x_history, dtype=float)
    y_arr = np.asarray(y_history, dtype=float)
    committee_predictions = []
    for row in np.asarray(bootstrap_indices, dtype=np.int64):
        sample = np.asarray(row, dtype=np.int64)
        model = fit_ridge(x_arr[sample], y_arr[sample])
        committee_predictions.append(model.predict(candidates))
    committee_variance = np.var(np.asarray(committee_predictions), axis=0)
    post_score = zscore(post)
    committee_score = zscore(committee_variance)
    score = post_score + committee_score
    index = int(np.argmax(score))
    details = {
        "posterior_variance": post.tolist(),
        "committee_variance": committee_variance.tolist(),
        "posterior_score": post_score.tolist(),
        "committee_score": committee_score.tolist(),
        "score": score.tolist(),
    }
    return np.asarray(candidates[index], dtype=float), index, details


@dataclass
class PathResult:
    x: np.ndarray
    y: np.ndarray
    steps: list[dict[str, Any]]
    role: str
    arm: str

    @property
    def coordinate_digest(self) -> str:
        return canonical_digest(np.asarray(self.x, dtype=float).round(15).tolist())


def _base_step(context: CellContext, role: str, arm: str, query_index: int) -> dict[str, Any]:
    return {
        "record_type": "step",
        "protocol_version": PROTOCOL_VERSION,
        "phase": context.phase,
        "block": int(context.block),
        "family": context.family,
        "role": role,
        "arm": arm,
        "query_index": int(query_index),
    }


def run_fixed_path(world: HiddenLawWorld, context: CellContext, fixed: np.ndarray, noise: np.ndarray, budget: int) -> PathResult:
    xs, ys, steps = [], [], []
    for q in range(int(budget)):
        start = time.perf_counter()
        query = np.asarray(fixed[q], dtype=float)
        outcome = world.observe(query, noise[q])
        elapsed = time.perf_counter() - start
        xs.append(query.copy())
        ys.append(float(outcome))
        rec = _base_step(context, "target", "fixed_diversity", q)
        rec.update({
            "coordinate": query.tolist(),
            "outcome": float(outcome),
            "noise_draw": float(noise[q]),
            "selection_source": "fixed_sequence",
            "selected_candidate_index": None,
            "candidate_digest": None,
            "committee_digest": None,
            "candidate_stream_digest": None,
            "committee_stream_digest": None,
            "selector_input_digest": canonical_digest({"query_index": q}),
            "selector_time_seconds": elapsed,
        })
        steps.append(rec)
    return PathResult(np.asarray(xs), np.asarray(ys), steps, "target", "fixed_diversity")


def run_selector_path(
    world: HiddenLawWorld,
    context: CellContext,
    fixed: np.ndarray,
    noise: np.ndarray,
    budget: int,
    arm: str,
    role: str,
) -> PathResult:
    if arm not in {"geometry_only", "hybrid_original"}:
        raise ValueError(f"unsupported selector arm: {arm}")
    xs, ys, steps = [], [], []
    for q in range(int(budget)):
        x_history = np.asarray(xs, dtype=float).reshape(-1, INPUT_DIM) if xs else np.empty((0, INPUT_DIM))
        y_history = np.asarray(ys, dtype=float)
        if q < COVERAGE_QUERIES:
            query = np.asarray(fixed[q], dtype=float)
            source = "fixed_prefix"
            selected_index = None
            cand_digest = None
            comm_digest = None
            cand_stream_digest = None
            comm_stream_digest = None
            input_digest = canonical_digest({"prefix_index": q})
            elapsed = 0.0
        else:
            candidates = candidate_pool(context, q)
            boot = committee_indices(context, q)
            cand_digest = canonical_digest(np.asarray(candidates).round(15).tolist())
            comm_digest = canonical_digest(np.asarray(boot).tolist())
            cand_stream_digest = stream_material_digest(context.root, context.phase, context.block, context.family, "design", "candidate_pool", q)
            comm_stream_digest = stream_material_digest(context.root, context.phase, context.block, context.family, "design", "committee_indices", q)
            start = time.perf_counter()
            if arm == "geometry_only":
                query, selected_index, details = geometry_choice(x_history, candidates)
                input_digest = canonical_digest({"x_history": x_history.round(15).tolist()})
            else:
                query, selected_index, details = hybrid_choice(x_history, y_history, candidates, boot)
                input_digest = canonical_digest({"x_history": x_history.round(15).tolist(), "y_history": y_history.round(15).tolist()})
            elapsed = time.perf_counter() - start
            source = arm
        outcome = world.observe(query, noise[q])
        xs.append(np.asarray(query, dtype=float).copy())
        ys.append(float(outcome))
        rec = _base_step(context, role, arm, q)
        rec.update({
            "coordinate": np.asarray(query, dtype=float).tolist(),
            "outcome": float(outcome),
            "noise_draw": float(noise[q]),
            "selection_source": source,
            "selected_candidate_index": selected_index,
            "candidate_digest": cand_digest,
            "committee_digest": comm_digest,
            "candidate_stream_digest": cand_stream_digest,
            "committee_stream_digest": comm_stream_digest,
            "selector_input_digest": input_digest,
            "selector_time_seconds": float(elapsed),
        })
        steps.append(rec)
    return PathResult(np.asarray(xs), np.asarray(ys), steps, role, arm)


def replay_path(world: HiddenLawWorld, context: CellContext, donor: PathResult, noise: np.ndarray, budget: int) -> PathResult:
    if len(donor.x) != int(budget):
        raise ValueError("donor path length does not match replay budget")
    ys, steps = [], []
    for q in range(int(budget)):
        query = np.asarray(donor.x[q], dtype=float)
        outcome = world.observe(query, noise[q])
        ys.append(float(outcome))
        donor_step = donor.steps[q]
        rec = _base_step(context, "target", "ghost_replay", q)
        rec.update({
            "coordinate": query.tolist(),
            "outcome": float(outcome),
            "noise_draw": float(noise[q]),
            "selection_source": "donor_replay",
            "selected_candidate_index": donor_step.get("selected_candidate_index"),
            "candidate_digest": donor_step.get("candidate_digest"),
            "committee_digest": donor_step.get("committee_digest"),
            "candidate_stream_digest": donor_step.get("candidate_stream_digest"),
            "committee_stream_digest": donor_step.get("committee_stream_digest"),
            "selector_input_digest": canonical_digest({"donor_coordinate_digest": donor.coordinate_digest, "query_index": q}),
            "selector_time_seconds": 0.0,
        })
        steps.append(rec)
    return PathResult(np.array(donor.x, dtype=float, copy=True), np.asarray(ys), steps, "target", "ghost_replay")


@dataclass
class EpisodeResult:
    arm: str
    path: PathResult
    final_noisy_nrmse: float
    noiseless_normalized_rmse: float | None
    noiseless_unnormalized_rmse: float
    postwarmup_mean_noisy_nrmse: float | None
    confidence: float
    claimed_law: bool
    queries_to_target: int
    audit_curve: list[dict[str, float | int]]
    evaluation_time_seconds: float


def evaluate_episode(world: HiddenLawWorld, path: PathResult, context: CellContext, validation_count: int = VALIDATION_COUNT, include_audit: bool = True, validation_override: tuple[np.ndarray, np.ndarray] | None = None) -> EpisodeResult:
    evaluation_start = time.perf_counter()
    if validation_override is None:
        x_val, y_val, _ = validation_data(world, context, validation_count)
    else:
        x_val, y_val = validation_override
    x_train = np.asarray(path.x, dtype=float)
    y_train = np.asarray(path.y, dtype=float)
    model = fit_ridge(x_train, y_train)
    confidence = cross_validated_confidence(x_train, y_train)
    final_noisy = normalized_rmse(model, x_val, y_val)

    signal = np.asarray(world.signal(x_val), dtype=float)
    residual = np.asarray(model.predict(x_val) - signal, dtype=float)
    noiseless_un = rmse(residual)
    signal_centered = signal - np.mean(signal)
    signal_scale = rmse(signal_centered)
    signal_scale_tolerance = 1e-12 * max(1.0, float(np.max(np.abs(signal))))
    noiseless_norm = float(noiseless_un / signal_scale) if signal_scale > signal_scale_tolerance else None

    audit = []
    first_target = len(x_train) + 1
    postwarmup_scores = []
    minimum_fit_rows = 6
    if include_audit:
        for count in range(minimum_fit_rows, len(x_train) + 1):
            prefix_model = fit_ridge(x_train[:count], y_train[:count])
            score = normalized_rmse(prefix_model, x_val, y_val)
            audit.append({"query_count": count, "normalized_rmse": float(score)})
            if first_target == len(x_train) + 1 and score <= TARGET_NORMALIZED_RMSE:
                first_target = count
            if count >= COVERAGE_QUERIES + 1:
                postwarmup_scores.append(float(score))
    postwarmup = float(np.mean(postwarmup_scores)) if postwarmup_scores else None
    return EpisodeResult(
        arm=path.arm,
        path=path,
        final_noisy_nrmse=float(final_noisy),
        noiseless_normalized_rmse=noiseless_norm,
        noiseless_unnormalized_rmse=float(noiseless_un),
        postwarmup_mean_noisy_nrmse=postwarmup,
        confidence=float(confidence),
        claimed_law=bool(confidence >= CLAIM_CONFIDENCE),
        queries_to_target=int(first_target),
        audit_curve=audit,
        evaluation_time_seconds=float(time.perf_counter() - evaluation_start),
    )


def validation_digest(context: CellContext, validation_count: int = VALIDATION_COUNT) -> str:
    x_rng = rng_for(context.root, context.phase, context.block, context.family, "validation", "validation_inputs")
    noise_rng = rng_for(context.root, context.phase, context.block, context.family, "validation", "validation_noise")
    x = x_rng.uniform(-1.0, 1.0, (int(validation_count), INPUT_DIM))
    noise = noise_rng.normal(0.0, 1.0, int(validation_count))
    return canonical_digest({"x": x.round(15).tolist(), "noise": noise.round(15).tolist()})


def stream_commitments(context: CellContext) -> dict[str, str]:
    def digest(role: str, stream: str, query_index: int = 0) -> str:
        return stream_material_digest(context.root, context.phase, context.block, context.family, role, stream, query_index)

    return {
        "target_world_latent": digest("target", "world_latent"),
        "donor_world_latent": digest("donor", "world_latent"),
        "target_query_noise": digest("target", "target_query_noise"),
        "donor_query_noise": digest("donor", "donor_query_noise"),
        "fixed_design": digest("design", "fixed_design"),
        "validation_inputs": digest("validation", "validation_inputs"),
        "validation_noise": digest("validation", "validation_noise"),
    }


@dataclass
class CellResult:
    context: CellContext
    target_world: HiddenLawWorld
    donor_world: HiddenLawWorld
    donor_path: PathResult
    episodes: dict[str, EpisodeResult]
    records: list[dict[str, Any]]
    wall_time_seconds: float


def run_cell(
    context: CellContext,
    budget: int = DEFAULT_BUDGET,
    validation_count: int = VALIDATION_COUNT,
    include_audit: bool = True,
    target_world_override: HiddenLawWorld | None = None,
    donor_world_override: HiddenLawWorld | None = None,
    target_noise_override: np.ndarray | None = None,
    donor_noise_override: np.ndarray | None = None,
    validation_override: tuple[np.ndarray, np.ndarray] | None = None,
    arm_order: Iterable[str] = TARGET_ARMS,
) -> CellResult:
    start = time.perf_counter()
    target_world, donor_world = make_cell_worlds(context)
    if target_world_override is not None:
        target_world = target_world_override
    if donor_world_override is not None:
        donor_world = donor_world_override
    fixed = fixed_sequence(context, budget)
    target_noise = np.asarray(target_noise_override if target_noise_override is not None else target_query_noise(context, budget), dtype=float)
    donor_noise = np.asarray(donor_noise_override if donor_noise_override is not None else donor_query_noise(context, budget), dtype=float)
    if len(target_noise) != budget or len(donor_noise) != budget:
        raise ValueError("noise stream length does not match budget")

    donor_target_arm = run_selector_path(donor_world, context, fixed, donor_noise, budget, "hybrid_original", "donor")
    donor_target_arm.arm = "ghost_replay"
    for donor_step in donor_target_arm.steps:
        donor_step["arm"] = "ghost_replay"
    donor_commitment = {
        "record_type": "donor_commitment",
        "protocol_version": PROTOCOL_VERSION,
        "phase": context.phase,
        "block": context.block,
        "family": context.family,
        "donor_coordinate_digest": donor_target_arm.coordinate_digest,
        "donor_outcome_digest": canonical_digest(np.asarray(donor_target_arm.y).round(15).tolist()),
    }

    paths: dict[str, PathResult] = {}
    records: list[dict[str, Any]] = [donor_commitment]
    for arm in arm_order:
        if arm not in TARGET_ARMS:
            raise ValueError(f"unknown target arm: {arm}")
        if arm == "fixed_diversity":
            path = run_fixed_path(target_world, context, fixed, target_noise, budget)
        elif arm == "geometry_only":
            path = run_selector_path(target_world, context, fixed, target_noise, budget, "geometry_only", "target")
        elif arm == "hybrid_original":
            path = run_selector_path(target_world, context, fixed, target_noise, budget, "hybrid_original", "target")
        else:
            path = replay_path(target_world, context, donor_target_arm, target_noise, budget)
        paths[arm] = path

    episodes = {arm: evaluate_episode(target_world, paths[arm], context, validation_count, include_audit, validation_override=validation_override) for arm in paths}
    val_digest = validation_digest(context, validation_count)
    commitments = stream_commitments(context)
    records.append({
        "record_type": "validation_reference",
        "protocol_version": PROTOCOL_VERSION,
        "phase": context.phase,
        "block": context.block,
        "family": context.family,
        "validation_count": int(validation_count),
        "validation_digest": val_digest,
        "stream_commitments": commitments,
    })
    for arm in TARGET_ARMS:
        if arm not in episodes:
            continue
        ep = episodes[arm]
        episode_record = {
            "record_type": "episode",
            "protocol_version": PROTOCOL_VERSION,
            "phase": context.phase,
            "block": context.block,
            "family": context.family,
            "role": "target",
            "arm": arm,
            "budget": int(budget),
            "final_noisy_nrmse": ep.final_noisy_nrmse,
            "noiseless_normalized_rmse": ep.noiseless_normalized_rmse,
            "noiseless_unnormalized_rmse": ep.noiseless_unnormalized_rmse,
            "postwarmup_mean_noisy_nrmse": ep.postwarmup_mean_noisy_nrmse,
            "confidence": ep.confidence,
            "claimed_law": ep.claimed_law,
            "queries_to_target": ep.queries_to_target,
            "acquisition_time_seconds": float(sum(float(step.get("selector_time_seconds") or 0.0) for step in ep.path.steps)),
            "evaluation_time_seconds": ep.evaluation_time_seconds,
            "noise_scale": float(target_world.noise_scale),
            "validation_digest": val_digest,
            "stream_commitments": commitments,
            "coordinate_digest": ep.path.coordinate_digest,
        }
        records.append(episode_record)
        records.extend(ep.path.steps)
    donor_episode_record = {
        "record_type": "episode",
        "protocol_version": PROTOCOL_VERSION,
        "phase": context.phase,
        "block": context.block,
        "family": context.family,
        "role": "donor",
        "arm": "ghost_replay",
        "budget": int(budget),
        "stream_commitments": stream_commitments(context),
        "acquisition_time_seconds": float(sum(float(step.get("selector_time_seconds") or 0.0) for step in donor_target_arm.steps)),
        "coordinate_digest": donor_target_arm.coordinate_digest,
        "outcome_digest": canonical_digest(np.asarray(donor_target_arm.y).round(15).tolist()),
    }
    records.append(donor_episode_record)
    records.extend(donor_target_arm.steps)
    return CellResult(context, target_world, donor_world, donor_target_arm, episodes, records, time.perf_counter() - start)




def run_cells(root: str, phase: str, blocks: Iterable[int], families: Iterable[str] = WORLD_FAMILIES, budget: int = DEFAULT_BUDGET, validation_count: int = VALIDATION_COUNT, include_audit: bool = True) -> list[CellResult]:
    results = []
    for block in blocks:
        for family in families:
            results.append(run_cell(CellContext(root, phase, int(block), family), budget=budget, validation_count=validation_count, include_audit=include_audit))
    return results


def run_development_cells(blocks: Iterable[int], families: Iterable[str] = WORLD_FAMILIES, budget: int = DEFAULT_BUDGET, validation_count: int = VALIDATION_COUNT, include_audit: bool = True) -> list[CellResult]:
    return run_cells(DEVELOPMENT_ROOT, "development", blocks, families, budget, validation_count, include_audit)


def episode_rows(results: Iterable[CellResult]) -> list[dict[str, Any]]:
    rows = []
    for cell in results:
        for arm, ep in sorted(cell.episodes.items()):
            rows.append({
                "phase": cell.context.phase,
                "block": cell.context.block,
                "family": cell.context.family,
                "arm": arm,
                "final_noisy_nrmse": ep.final_noisy_nrmse,
                "noiseless_normalized_rmse": ep.noiseless_normalized_rmse,
                "noiseless_unnormalized_rmse": ep.noiseless_unnormalized_rmse,
                "postwarmup_mean_noisy_nrmse": ep.postwarmup_mean_noisy_nrmse,
                "confidence": ep.confidence,
                "claimed_law": ep.claimed_law,
                "queries_to_target": ep.queries_to_target,
            })
    return rows



def source_file_digests() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parent.parent
    relative_paths = [
        "marketzero/mzib.py",
        "marketzero/mzib02.py",
        "scripts/check_mzib02_development.py",
        "scripts/run_mzib02_validation.py",
        "tests/test_mzib02.py",
        "docs/mzib0_2_preregistration.md",
    ]
    digests = {}
    for relative in relative_paths:
        path = repo_root / relative
        digests[relative] = bytes_digest(path.read_bytes()) if path.exists() else "MISSING"
    return digests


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
    return {
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy_version,
        "platform": platform.platform(),
        "machine": platform.node(),
        "cpu_count": os.cpu_count(),
        "git_revision": revision,
        "source_file_sha256": source_file_digests(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
    }


def provenance_metadata(root_commitments: dict[str, str]) -> dict[str, Any]:
    environment = environment_metadata()
    return {
        "protocol_version": PROTOCOL_VERSION,
        "source_revision": environment["git_revision"],
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "stream_manifest_sha256": stream_manifest_sha256(),
        "root_commitments": root_commitments,
    }


class InvalidResourceError(RuntimeError):
    pass

def validate_required_record(record: dict[str, Any]) -> list[str]:
    required = {
        "step": ["record_type", "protocol_version", "phase", "block", "family", "role", "arm", "query_index", "coordinate", "outcome", "noise_draw", "selection_source"],
        "episode": ["record_type", "protocol_version", "phase", "block", "family", "role", "arm", "budget"],
        "donor_commitment": ["record_type", "protocol_version", "phase", "block", "family", "donor_coordinate_digest", "donor_outcome_digest"],
        "validation_reference": ["record_type", "protocol_version", "phase", "block", "family", "validation_count", "validation_digest", "stream_commitments"],
        "integrity": ["record_type", "protocol_version", "phase", "integrity_scope", "checks", "all_integrity_checks_pass"],
    }
    kind = record.get("record_type")
    if kind not in required:
        return [f"unknown record_type: {kind}"]
    missing = [key for key in required[kind] if key not in record]
    errors = [f"missing required field: {key}" for key in missing]
    if record.get("protocol_version") != PROTOCOL_VERSION:
        errors.append("protocol version mismatch")
    if kind == "step":
        coord = record.get("coordinate")
        if not isinstance(coord, list) or len(coord) != INPUT_DIM or not all(np.isfinite(coord)):
            errors.append("malformed coordinate")
        if not np.isfinite(record.get("outcome", np.nan)):
            errors.append("malformed outcome")
    return errors


def validate_records(records: Iterable[dict[str, Any]]) -> None:
    records = list(records)
    errors = []
    seen_steps = set()
    target_episodes = {}
    donor_episodes = {}
    validation_refs = {}
    donor_commitments = {}
    step_counts = {}
    for index, record in enumerate(records):
        record_errors = validate_required_record(record)
        errors.extend(f"record {index}: {err}" for err in record_errors)
        kind = record.get("record_type")
        cell_key = (record.get("phase"), record.get("block"), record.get("family"))
        if kind == "step":
            key = (record.get("phase"), record.get("block"), record.get("family"), record.get("role"), record.get("arm"), record.get("query_index"))
            if key in seen_steps:
                errors.append(f"record {index}: duplicate step {key}")
            seen_steps.add(key)
            step_counts[(record.get("phase"), record.get("block"), record.get("family"), record.get("role"), record.get("arm"))] = step_counts.get((record.get("phase"), record.get("block"), record.get("family"), record.get("role"), record.get("arm")), 0) + 1
        elif kind == "episode":
            ep_key = (record.get("phase"), record.get("block"), record.get("family"), record.get("role"), record.get("arm"))
            if ep_key in target_episodes or ep_key in donor_episodes:
                errors.append(f"record {index}: duplicate episode {ep_key}")
            if record.get("role") == "target":
                target_episodes[ep_key] = record
            elif record.get("role") == "donor":
                donor_episodes[ep_key] = record
        elif kind == "validation_reference":
            validation_refs[cell_key] = validation_refs.get(cell_key, 0) + 1
        elif kind == "donor_commitment":
            donor_commitments[cell_key] = donor_commitments.get(cell_key, 0) + 1
    if target_episodes:
        cell_keys = {(key[0], key[1], key[2]) for key in target_episodes}
        for cell_key in sorted(cell_keys):
            if validation_refs.get(cell_key, 0) != 1:
                errors.append(f"cell {cell_key}: expected exactly one validation_reference")
            if donor_commitments.get(cell_key, 0) != 1:
                errors.append(f"cell {cell_key}: expected exactly one donor_commitment")
            target_arms = {key[4] for key in target_episodes if (key[0], key[1], key[2]) == cell_key}
            if target_arms != set(TARGET_ARMS):
                errors.append(f"cell {cell_key}: incomplete target arms {sorted(target_arms)}")
            donor_keys = [key for key in donor_episodes if (key[0], key[1], key[2]) == cell_key and key[4] == "ghost_replay"]
            if len(donor_keys) != 1:
                errors.append(f"cell {cell_key}: expected one donor episode")
            for key, episode in target_episodes.items():
                if (key[0], key[1], key[2]) != cell_key:
                    continue
                expected = int(episode.get("budget", -1))
                actual = step_counts.get(key, 0)
                if actual != expected:
                    errors.append(f"episode {key}: expected {expected} steps, found {actual}")
            for key in donor_keys:
                expected = int(donor_episodes[key].get("budget", -1))
                actual = step_counts.get(key, 0)
                if actual != expected:
                    errors.append(f"episode {key}: expected {expected} donor steps, found {actual}")
    if errors:
        raise ValueError("invalid MZIB-0.2 evidence: " + "; ".join(errors[:20]))


def validate_grid(rows: list[dict[str, Any]], blocks: int = VALIDATION_BLOCKS) -> None:
    expected = {(block, family, arm) for block in range(blocks) for family in WORLD_FAMILIES for arm in TARGET_ARMS}
    actual = [(int(row["block"]), row["family"], row["arm"]) for row in rows]
    if len(actual) != len(set(actual)):
        raise ValueError("duplicate grid cells")
    missing = expected - set(actual)
    extra = set(actual) - expected
    if missing or extra:
        raise ValueError(f"incomplete Cartesian grid: missing={len(missing)} extra={len(extra)}")


def exact_null_upper_bound(claims: int, total: int, alpha: float = 0.05) -> float:
    if claims < 0 or total <= 0 or claims > total:
        raise ValueError("invalid claim count")
    if claims == total:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - alpha, claims + 1, total - claims))


def make_integrity_record(phase: str, checks: dict[str, bool], scope: str) -> dict[str, Any]:
    return {
        "record_type": "integrity",
        "protocol_version": PROTOCOL_VERSION,
        "phase": phase,
        "integrity_scope": scope,
        "checks": {str(key): bool(value) for key, value in sorted(checks.items())},
        "all_integrity_checks_pass": bool(all(checks.values())),
    }


def analyze_validation_rows(rows: list[dict[str, Any]], blocks: int = VALIDATION_BLOCKS, bootstrap_draws: int = BOOTSTRAP_DRAWS, integrity_passed: bool = False) -> dict[str, Any]:
    validate_grid(rows, blocks)
    by_cell = {(int(r["block"]), r["family"], r["arm"]): float(r["final_noisy_nrmse"]) for r in rows}
    block_values: dict[str, np.ndarray] = {name: np.zeros(blocks, dtype=np.float64) for name in ("A", "B", "C", "F_minus_H")}
    for block in range(blocks):
        for name, numerator, denominator in (
            ("A", "geometry_only", "hybrid_original"),
            ("B", "ghost_replay", "hybrid_original"),
            ("C", "geometry_only", "ghost_replay"),
            ("F_minus_H", "fixed_diversity", "hybrid_original"),
        ):
            diffs = [by_cell[(block, family, numerator)] - by_cell[(block, family, denominator)] for family in SIGNAL_FAMILIES]
            block_values[name][block] = float(np.mean(diffs))

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_ANALYSIS_SEED))
    boot = rng.integers(0, blocks, size=(int(bootstrap_draws), blocks), dtype=np.int64)
    results: dict[str, dict[str, Any]] = {}
    for name, values in block_values.items():
        samples = np.asarray(values[boot].mean(axis=1), dtype=np.float64)
        lower, upper = np.quantile(samples, [0.025, 0.975], method="linear")
        results[name] = {
            "mean": float(np.mean(values)),
            "lower": float(lower),
            "upper": float(upper),
            "wins": int(np.sum(values > 0.0)),
            "ties": int(np.sum(values == 0.0)),
            "losses": int(np.sum(values < 0.0)),
        }

    a = results["A"]
    if a["lower"] > PRACTICAL_MARGIN:
        a_decision = "PASS"
    elif a["upper"] < PRACTICAL_MARGIN:
        a_decision = "FAIL"
    else:
        a_decision = "INCONCLUSIVE"

    b = results["B"]
    if a_decision == "PASS":
        if b["lower"] > 0.0:
            b_decision = "POSITIVE"
        elif b["upper"] < 0.0:
            b_decision = "OPPOSITE_DIRECTION"
        else:
            b_decision = "INCONCLUSIVE"
    else:
        b_decision = "NOT_TESTED_CONFIRMATORILY"

    null_rows = [row for row in rows if row["family"] == "null" and row["arm"] == "hybrid_original"]
    null_claims = int(sum(bool(row["claimed_law"]) for row in null_rows))
    null_upper = exact_null_upper_bound(null_claims, len(null_rows)) if null_rows else 1.0
    adoption = {
        "research_shortlist": bool(
            a_decision == "PASS"
            and b_decision == "POSITIVE"
            and results["F_minus_H"]["lower"] > 0.0
            and null_upper <= 0.10
            and integrity_passed
        ),
        "null_claims": null_claims,
        "null_total": len(null_rows),
        "null_exact_upper_95": null_upper,
        "cost_decision": "COST_DECISION_DEFERRED",
    }
    secondary = {}
    for arm in TARGET_ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        non_null = [row for row in arm_rows if row["family"] != "null"]
        null = [row for row in arm_rows if row["family"] == "null"]
        noiseless_values = [float(row["noiseless_normalized_rmse"]) for row in non_null if row.get("noiseless_normalized_rmse") is not None]
        postwarmup_values = [float(row["postwarmup_mean_noisy_nrmse"]) for row in non_null if row.get("postwarmup_mean_noisy_nrmse") is not None]
        secondary[arm] = {
            "mean_noiseless_normalized_rmse_non_null": float(np.mean(noiseless_values)) if noiseless_values else None,
            "mean_noiseless_unnormalized_rmse_null": float(np.mean([float(row["noiseless_unnormalized_rmse"]) for row in null])) if null else None,
            "mean_postwarmup_noisy_nrmse_non_null": float(np.mean(postwarmup_values)) if postwarmup_values else None,
            "null_claim_rate": float(np.mean([bool(row["claimed_law"]) for row in null])) if null else None,
        }
    return {
        "decisions": {"A_committee_efficacy": a_decision, "B_episode_specific_feedback": b_decision, "adoption": adoption},
        "contrasts": results,
        "secondary_endpoints_descriptive": secondary,
        "arithmetic_identity_max_abs_error": float(np.max(np.abs(block_values["A"] - (block_values["B"] + block_values["C"])))),
        "bootstrap": {
            "seed": BOOTSTRAP_ANALYSIS_SEED,
            "draws": int(bootstrap_draws),
            "shape": [int(bootstrap_draws), int(blocks)],
            "matrix_sha256": bytes_digest(boot.tobytes()),
            "quantile_method": "linear",
            "quantiles": [0.025, 0.975],
        },
    }


def serialize_evidence_bundle(records: list[dict[str, Any]], metadata: dict[str, Any]) -> tuple[bytes, bytes, dict[str, Any]]:
    validate_records(records)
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


def write_evidence_bundle(records: list[dict[str, Any]], path: Path, metadata: dict[str, Any], enforce_cap: bool = False) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite evidence bundle: {path}")
    _, compressed, info = serialize_evidence_bundle(records, metadata)
    if enforce_cap and len(compressed) > EVIDENCE_CAP_BYTES:
        raise InvalidResourceError(f"compressed evidence bundle exceeds cap: {len(compressed)} > {EVIDENCE_CAP_BYTES}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(compressed)
    return {"path": str(path), **info}
