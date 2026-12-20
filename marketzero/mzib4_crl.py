"""MZIB-4 cross-regime research-policy learning benchmark primitives.

Research-only synthetic benchmark code. No official validation is authorized by
this module alone and no market or trading claim is made.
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
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import threadpoolctl

from marketzero.mzib02 import bytes_digest, canonical_digest, canonical_json
from marketzero.mzib3_pg import (
    BUDGET,
    CANDIDATE_COUNT,
    INITIAL_QUERIES,
    MODELS,
    REFERENCE_X,
    GAMMA,
    TAU,
    BayesModel,
    fit_models,
    geometry_reductions,
    openblas_runtime_info,
    phi,
    posterior_predictive,
    pinned_openblas_ok,
)

PROTOCOL_VERSION = "MZIB4-CRL-SCIENCE-v1.0"
PREREGISTRATION_SHA256 = "20cfdb479dc6f88952b29d621a82512fe45971982a4800ea7f0033aee998871a"
DEVELOPMENT_ROOT = "mzib4-crl-development-root-v1"
BOOTSTRAP_ANALYSIS_SEED = 2026122401
BOOTSTRAP_DRAWS = 20000
PRACTICAL_MARGIN = 0.005
EVIDENCE_CAP_BYTES = 100 * 1024 * 1024
WALL_CAP_SECONDS = 3 * 60 * 60

VALIDATION_PROGRAMS = 128
DEVELOPMENT_PROGRAMS = 16
EPISODES_PER_PROGRAM = 192
FINAL_QUARTER_START = 144
VALIDATION_COUNT = 256
FEEDBACK_COUNT = 1024
EPSILON = 0.10

REGIMES = ("correct_gaussian", "heavytail_noise", "misspecified_mean", "low_noise_correct")
REGIME_SIGMA = {"correct_gaussian": 0.35, "heavytail_noise": 0.35, "misspecified_mean": 0.35, "low_noise_correct": 0.10}
POWERS = (0.0, 0.5, 1.0, 2.0)
POWER_NAMES = {0.0: "p0", 0.5: "p05", 1.0: "p1", 2.0: "p2"}
CONTROLLERS = (
    "uniform_random",
    "fixed_label0",
    "sweep_then_greedy",
    "meta_epsilon",
    "fixed_p0",
    "fixed_p05",
    "fixed_p1",
    "fixed_p2",
    "oracle_best_fixed",
    "oracle_per_episode",
)
PHASE_IDS = {"development": 1, "validation": 2}
STREAM_IDS = {
    "regime_schedule": 1,
    "model_order": 2,
    "coefficients": 3,
    "initial_design": 4,
    "candidate_pool": 5,
    "query_noise": 6,
    "validation_inputs": 7,
    "feedback_inputs": 8,
    "feedback_noise": 9,
    "label_permutation": 10,
    "uniform_choices": 11,
    "epsilon_exploration": 12,
}


class InvalidEvidenceError(ValueError):
    pass


def stream_seed(root: str, phase: str | int, program: int, episode: int, stream: str, index: int = 0) -> int:
    phase_id = PHASE_IDS[phase] if isinstance(phase, str) else int(phase)
    material = "|".join([
        "mzib4-crl-stream-v1",
        str(root),
        str(phase_id),
        str(int(program)),
        str(int(episode)),
        str(STREAM_IDS[stream] if isinstance(stream, str) else int(stream)),
        str(int(index)),
    ])
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def stream_rng(root: str, phase: str | int, program: int, episode: int, stream: str, index: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(stream_seed(root, phase, program, episode, stream, index)))


def stream_commitment(root: str, phase: str, program: int, episode: int, stream: str, index: int = 0) -> str:
    material = "|".join([
        "mzib4-crl-stream-v1",
        str(root),
        str(PHASE_IDS[phase]),
        str(int(program)),
        str(int(episode)),
        str(STREAM_IDS[stream]),
        str(int(index)),
    ])
    return hashlib.sha256(material.encode()).hexdigest()


def global_stream_seed(root: str, phase: str, stream: str) -> int:
    material = "|".join(["mzib4-crl-global-v1", str(root), str(PHASE_IDS[phase]), stream])
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "little")


def global_rng(root: str, phase: str, stream: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(global_stream_seed(root, phase, stream)))


def program_count(phase: str) -> int:
    return VALIDATION_PROGRAMS if phase == "validation" else DEVELOPMENT_PROGRAMS


def regime_schedule(root: str, phase: str) -> list[str]:
    n = program_count(phase)
    per = n // len(REGIMES)
    if per * len(REGIMES) != n:
        raise RuntimeError("program count is not divisible by regime count")
    base = [r for r in REGIMES for _ in range(per)]
    order = global_rng(root, phase, "regime_schedule").permutation(len(base))
    return [base[int(i)] for i in order]


def model_order(root: str, phase: str, program: int) -> list[str]:
    per = EPISODES_PER_PROGRAM // len(MODELS)
    if per * len(MODELS) != EPISODES_PER_PROGRAM:
        raise RuntimeError("episode count is not divisible by model count")
    base = [m for m in MODELS for _ in range(per)]
    order = stream_rng(root, phase, program, 0, "model_order").permutation(len(base))
    return [base[int(i)] for i in order]


def draw_coefficients(root: str, phase: str, program: int, episode: int, model: str) -> tuple[np.ndarray, dict[str, Any]]:
    accepted = None
    draws = 0
    fallback = False
    for draw in range(64):
        draws = draw + 1
        coef = stream_rng(root, phase, program, episode, "coefficients", draw).normal(0.0, TAU, 3)
        signal = phi(model, REFERENCE_X) @ coef
        scale = float(np.sqrt(np.mean((signal - np.mean(signal)) ** 2)))
        if scale >= 0.05:
            accepted = coef
            break
    if accepted is None:
        accepted = np.array([0.0, 0.8, 0.0])
        fallback = True
    return accepted, {"coefficient_draws": draws, "coefficient_fallback": fallback, "coefficient_digest": canonical_digest(accepted.tolist())}


HEAVYTAIL_THRESHOLD = 1.6448536269514722


def transform_noise(regime: str, z: float) -> float:
    if regime != "heavytail_noise":
        return float(z)
    mult = 5.0 if abs(float(z)) > HEAVYTAIL_THRESHOLD else 1.0
    return float(z) * mult / math.sqrt(3.4)


def transform_noise_array(regime: str, z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    if regime != "heavytail_noise":
        return arr.copy()
    mult = np.where(np.abs(arr) > HEAVYTAIL_THRESHOLD, 5.0, 1.0)
    return arr * mult / math.sqrt(3.4)


class CRLWorld:
    def __init__(self, base_model: str, coefficients: np.ndarray, noise_scale: float, regime: str):
        self.base_model = base_model
        self.model = base_model
        self.model_index = MODELS.index(base_model)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.noise_scale = float(noise_scale)
        self.regime = regime

    def signal(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        one = arr.ndim == 1
        if one:
            arr = arr.reshape(1, -1)
        out = phi(self.base_model, arr) @ self.coefficients
        if self.regime == "misspecified_mean":
            out = out + 0.65 * (arr[:, 0] ** 2 - 1.0 / 3.0) + 0.45 * np.sin(2.0 * np.pi * arr[:, 2]) * arr[:, 3]
        return out[0] if one else out

    def observe(self, x: np.ndarray, noise_draw: float) -> float:
        return float(self.signal(x) + self.noise_scale * transform_noise(self.regime, noise_draw))


def make_world(root: str, phase: str, program: int, episode: int, regime: str) -> tuple[CRLWorld, dict[str, Any]]:
    model = model_order(root, phase, program)[episode]
    coef, info = draw_coefficients(root, phase, program, episode, model)
    return CRLWorld(model, coef, REGIME_SIGMA[regime], regime), info


def initial_design(root: str, phase: str, program: int, episode: int) -> np.ndarray:
    return stream_rng(root, phase, program, episode, "initial_design").uniform(-1.0, 1.0, (INITIAL_QUERIES, 4))


def candidate_pool(root: str, phase: str, program: int, episode: int, query_index: int) -> np.ndarray:
    return stream_rng(root, phase, program, episode, "candidate_pool", query_index).uniform(-1.0, 1.0, (CANDIDATE_COUNT, 4))


def query_noise(root: str, phase: str, program: int, episode: int) -> np.ndarray:
    return stream_rng(root, phase, program, episode, "query_noise").normal(0.0, 1.0, BUDGET)


def validation_inputs(root: str, phase: str, program: int, episode: int) -> np.ndarray:
    return stream_rng(root, phase, program, episode, "validation_inputs").uniform(-1.0, 1.0, (VALIDATION_COUNT, 4))


def feedback_inputs(root: str, phase: str, program: int, episode: int) -> np.ndarray:
    return stream_rng(root, phase, program, episode, "feedback_inputs").uniform(-1.0, 1.0, (FEEDBACK_COUNT, 4))


def feedback_noise(root: str, phase: str, program: int, episode: int) -> np.ndarray:
    return stream_rng(root, phase, program, episode, "feedback_noise").normal(0.0, 1.0, FEEDBACK_COUNT)


def label_permutation(root: str, phase: str, program: int) -> np.ndarray:
    return np.asarray(stream_rng(root, phase, program, 0, "label_permutation").permutation(len(POWERS)), dtype=int)


def uniform_label_draw(root: str, phase: str, program: int, episode: int) -> int:
    return int(stream_rng(root, phase, program, episode, "uniform_choices").integers(0, len(POWERS)))


def epsilon_draws(root: str, phase: str, program: int, episode: int) -> tuple[float, int]:
    rng = stream_rng(root, phase, program, episode, "epsilon_exploration")
    return float(rng.uniform()), int(rng.integers(0, len(POWERS)))


def power_weights(weights: np.ndarray, power: float) -> np.ndarray:
    if float(power) == 0.0:
        return np.full_like(weights, 1.0 / len(weights), dtype=float)
    ww = np.power(np.maximum(weights, 0.0), float(power))
    total = float(np.sum(ww))
    if not np.isfinite(total) or total <= 0.0:
        return np.full_like(weights, 1.0 / len(weights), dtype=float)
    return ww / total


def choose_power_candidate(power: float, fits: list[BayesModel], candidates: np.ndarray) -> tuple[int, dict[str, float]]:
    fixed_scores, per_model = geometry_reductions(fits, candidates)
    weights, _ = posterior_predictive(fits, candidates)
    ww = power_weights(weights, power)
    scores = per_model @ ww
    idx = int(np.argmax(scores))
    return idx, {"acquisition_score": float(scores[idx]), "fixed_geometry_score": float(fixed_scores[idx]), "posterior_entropy": float(-np.sum(weights * np.log(np.maximum(weights, 1e-300))))}


def noiseless_error(world: CRLWorld, x: np.ndarray, y: np.ndarray, xval: np.ndarray) -> tuple[float, float]:
    fits = fit_models(x, y, world.noise_scale)
    weights, preds = posterior_predictive(fits, xval)
    pred = preds @ weights
    truth = world.signal(xval)
    scale = float(np.sqrt(np.mean((truth - np.mean(truth)) ** 2)))
    if scale <= 1e-14:
        raise FloatingPointError("degenerate validation signal scale")
    return float(np.sqrt(np.mean((pred - truth) ** 2)) / scale), scale


def noisy_feedback_reward_details(world: CRLWorld, x: np.ndarray, y: np.ndarray, xfb: np.ndarray, zfb: np.ndarray) -> tuple[float, dict[str, float]]:
    fits = fit_models(x, y, world.noise_scale)
    weights, preds = posterior_predictive(fits, xfb)
    pred = preds @ weights
    truth = world.signal(xfb)
    noise = transform_noise_array(world.regime, zfb)
    yfb = truth + world.noise_scale * noise
    centered = yfb - np.mean(yfb)
    total_var = float(np.mean(centered**2))
    if not np.isfinite(total_var) or total_var <= 1e-10:
        raise FloatingPointError("degenerate feedback total variance")
    noise_var = world.noise_scale**2
    adjusted_mse = float(np.mean((pred - yfb) ** 2) - noise_var)
    reward = -adjusted_mse / total_var
    return float(reward), {"feedback_adjusted_mse": adjusted_mse, "feedback_total_variance": total_var, "feedback_noise_variance": float(noise_var)}


def noisy_feedback_reward(world: CRLWorld, x: np.ndarray, y: np.ndarray, xfb: np.ndarray, zfb: np.ndarray) -> float:
    return noisy_feedback_reward_details(world, x, y, xfb, zfb)[0]


def run_episode_power(root: str, phase: str, program: int, episode: int, power: float, world: CRLWorld) -> dict[str, Any]:
    init = initial_design(root, phase, program, episode)
    noise = query_noise(root, phase, program, episode)
    xval = validation_inputs(root, phase, program, episode)
    xfb = feedback_inputs(root, phase, program, episode)
    zfb = feedback_noise(root, phase, program, episode)
    xs: list[np.ndarray] = []
    ys: list[float] = []
    acquisition_rows: list[dict[str, Any]] = []
    for q in range(BUDGET):
        if q < INITIAL_QUERIES:
            x = np.asarray(init[q], dtype=float).copy()
        else:
            cand = candidate_pool(root, phase, program, episode, q)
            fits = fit_models(np.asarray(xs), np.asarray(ys), world.noise_scale)
            selected, info = choose_power_candidate(power, fits, cand)
            x = np.asarray(cand[selected], dtype=float).copy()
            acquisition_rows.append({"query_index": q, "selected_index": selected, **info})
        xs.append(x.copy())
        ys.append(world.observe(x, noise[q]))
    xarr = np.asarray(xs, dtype=float)
    yarr = np.asarray(ys, dtype=float)
    error, validation_scale = noiseless_error(world, xarr, yarr, xval)
    reward, feedback_info = noisy_feedback_reward_details(world, xarr, yarr, xfb, zfb)
    return {
        "power": float(power),
        "error": float(error),
        "reward": float(reward),
        **feedback_info,
        "validation_signal_scale": float(validation_scale),
        "x_digest": canonical_digest(xarr.tolist()),
        "y_digest": canonical_digest(yarr.tolist()),
        "acquisition_digest": canonical_digest(acquisition_rows),
    }


def run_episode(task: tuple[str, str, int, int, str]) -> dict[str, Any]:
    root, phase, program, episode, regime = task
    started = time.time()
    world, coef_info = make_world(root, phase, program, episode, regime)
    policies = {POWER_NAMES[p]: run_episode_power(root, phase, program, episode, p, world) for p in POWERS}
    commitments = {
        "initial_design": stream_commitment(root, phase, program, episode, "initial_design"),
        "candidate_pool_first": stream_commitment(root, phase, program, episode, "candidate_pool", INITIAL_QUERIES),
        "query_noise": stream_commitment(root, phase, program, episode, "query_noise"),
        "validation_inputs": stream_commitment(root, phase, program, episode, "validation_inputs"),
        "feedback_inputs": stream_commitment(root, phase, program, episode, "feedback_inputs"),
        "feedback_noise": stream_commitment(root, phase, program, episode, "feedback_noise"),
        "coefficients_first": stream_commitment(root, phase, program, episode, "coefficients", 0),
    }
    return {
        "row_type": "episode",
        "program": int(program),
        "episode": int(episode),
        "regime": regime,
        "true_model": world.base_model,
        "noise_scale": world.noise_scale,
        **coef_info,
        "stream_commitments": commitments,
        "policies": policies,
        "wall_time_seconds": float(time.time() - started),
    }


class EmpiricalMeanLearner:
    def __init__(self, epsilon: bool):
        self.counts = np.zeros(len(POWERS), dtype=int)
        self.sums = np.zeros(len(POWERS), dtype=float)
        self.epsilon = epsilon

    def choose(self, episode: int, exploration: tuple[float, int] | None = None) -> tuple[int, bool]:
        if episode < len(POWERS):
            return int(episode), False
        means = self.sums / np.maximum(self.counts, 1)
        exploit = int(np.argmax(means))
        if not self.epsilon:
            return exploit, False
        if exploration is None:
            raise ValueError("epsilon exploration draw required")
        u, random_label = exploration
        if u < EPSILON:
            return int(random_label), True
        return exploit, False

    def observe(self, label: int, reward: float) -> None:
        self.counts[int(label)] += 1
        self.sums[int(label)] += float(reward)


def simulate_program_controllers(root: str, phase: str, program: int, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(episodes, key=lambda r: int(r["episode"]))
    if len(ordered) != EPISODES_PER_PROGRAM:
        raise ValueError("program episode count mismatch")
    perm = label_permutation(root, phase, program)
    inverse = {int(power_index): label for label, power_index in enumerate(perm)}
    power_index = {POWER_NAMES[p]: i for i, p in enumerate(POWERS)}
    means = {}
    for pname in power_index:
        means[pname] = float(np.mean([float(ep["policies"][pname]["error"]) for ep in ordered]))
    oracle_fixed = min(power_index, key=lambda p: (means[p], power_index[p]))
    learners = {"sweep_then_greedy": EmpiricalMeanLearner(False), "meta_epsilon": EmpiricalMeanLearner(True)}
    rows: list[dict[str, Any]] = []
    for ep in ordered:
        e = int(ep["episode"])
        errs = {p: float(ep["policies"][p]["error"]) for p in power_index}
        rews = {p: float(ep["policies"][p]["reward"]) for p in power_index}
        choices: dict[str, tuple[int, bool]] = {}
        choices["uniform_random"] = (uniform_label_draw(root, phase, program, e), True)
        choices["fixed_label0"] = (0, False)
        for cname, learner in learners.items():
            exploration = epsilon_draws(root, phase, program, e) if cname == "meta_epsilon" and e >= len(POWERS) else None
            choices[cname] = learner.choose(e, exploration)
        controller_rows: dict[str, dict[str, Any]] = {}
        for cname in ("uniform_random", "fixed_label0", "sweep_then_greedy", "meta_epsilon"):
            label, explored = choices[cname]
            pname = list(power_index)[int(perm[label])]
            reward = rews[pname]
            if cname in learners:
                learners[cname].observe(label, reward)
            controller_rows[cname] = {"label": int(label), "semantic_policy": pname, "reward": float(reward), "error": errs[pname], "explored": bool(explored)}
        for power in POWERS:
            pname = POWER_NAMES[power]
            controller_rows["fixed_" + pname] = {"label": inverse[power_index[pname]], "semantic_policy": pname, "reward": rews[pname], "error": errs[pname], "explored": False}
        best_episode = min(power_index, key=lambda p: (errs[p], power_index[p]))
        for pname, cname in ((oracle_fixed, "oracle_best_fixed"), (best_episode, "oracle_per_episode")):
            controller_rows[cname] = {"label": inverse[power_index[pname]], "semantic_policy": pname, "reward": rews[pname], "error": errs[pname], "explored": False}
        for cname in CONTROLLERS:
            row = {"record_type": "controller_step", "program": int(program), "episode": e, "regime": ep["regime"], "controller": cname, **controller_rows[cname]}
            rows.append(row)
    return rows


def power_digest_metadata() -> dict[str, Any]:
    return {"powers": list(POWERS), "power_names": POWER_NAMES, "epsilon": EPSILON, "controllers": list(CONTROLLERS)}


def generate_policy_episodes(root: str, phase: str, workers: int = 8) -> tuple[list[dict[str, Any]], list[str]]:
    schedule = regime_schedule(root, phase)
    tasks = [(root, phase, program, episode, schedule[program]) for program in range(program_count(phase)) for episode in range(EPISODES_PER_PROGRAM)]
    with Pool(int(workers)) as pool:
        rows = pool.map(run_episode, tasks, chunksize=1)
    rows.sort(key=lambda r: (int(r["program"]), int(r["episode"])))
    return rows, schedule


def controller_rows_from_episodes(root: str, phase: str, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for program in range(program_count(phase)):
        eps = [r for r in episodes if int(r["program"]) == program]
        rows.extend(simulate_program_controllers(root, phase, program, eps))
    return rows


def program_error_table(controller_rows: list[dict[str, Any]], final_only: bool = True) -> dict[str, dict[int, float]]:
    sums: dict[str, dict[int, float]] = {c: {} for c in CONTROLLERS}
    counts: dict[str, dict[int, int]] = {c: {} for c in CONTROLLERS}
    for row in controller_rows:
        if final_only and int(row["episode"]) < FINAL_QUARTER_START:
            continue
        c = row["controller"]
        p = int(row["program"])
        sums[c][p] = sums[c].get(p, 0.0) + float(row["error"])
        counts[c][p] = counts[c].get(p, 0) + 1
    return {c: {p: sums[c][p] / counts[c][p] for p in sums[c]} for c in CONTROLLERS}


def stratified_bootstrap_differences(values_a: dict[int, float], values_b: dict[int, float], regimes: list[str], seed: int = BOOTSTRAP_ANALYSIS_SEED, draws: int = BOOTSTRAP_DRAWS) -> dict[str, Any]:
    diffs = {p: float(values_a[p] - values_b[p]) for p in values_a}
    out = {"mean": float(np.mean(list(diffs.values())))}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(draws):
        sample = []
        for regime in REGIMES:
            idx = [p for p, r in enumerate(regimes) if r == regime]
            sample.extend(rng.choice(idx, len(idx), replace=True).tolist())
        boots.append(float(np.mean([diffs[p] for p in sample])))
    out["interval"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    if out["interval"][0] > PRACTICAL_MARGIN:
        out["decision"] = "PASS"
    elif out["interval"][1] < 0.0:
        out["decision"] = "FAIL"
    else:
        out["decision"] = "INCONCLUSIVE"
    return out


def controller_selection_diagnostics(controller_rows: list[dict[str, Any]], schedule: list[str]) -> dict[str, Any]:
    windows = {"all_episodes": lambda e: True, "final_quarter": lambda e: int(e) >= FINAL_QUARTER_START}
    selections: dict[str, Any] = {}
    exploration: dict[str, Any] = {}
    for regime in REGIMES:
        programs = {p for p, r in enumerate(schedule) if r == regime}
        rows = [row for row in controller_rows if int(row["program"]) in programs]
        exploration[regime] = {}
        for cname in CONTROLLERS:
            crows = [row for row in rows if row["controller"] == cname]
            explored = sum(1 for row in crows if bool(row.get("explored")))
            exploration[regime][cname] = {"episodes": len(crows), "explored": int(explored), "rate": float(explored / len(crows)) if crows else 0.0}
    for window_name, include in windows.items():
        selections[window_name] = {}
        for regime in REGIMES:
            programs = {p for p, r in enumerate(schedule) if r == regime}
            selections[window_name][regime] = {}
            for cname in CONTROLLERS:
                counts = {pname: 0 for pname in POWER_NAMES.values()}
                for row in controller_rows:
                    if int(row["program"]) in programs and row["controller"] == cname and include(row["episode"]):
                        counts[row["semantic_policy"]] += 1
                selections[window_name][regime][cname] = counts
    return {"selection_counts": selections, "exploration_counts": exploration}


def reward_error_alignment_diagnostics(controller_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fixed = ["fixed_p0", "fixed_p05", "fixed_p1", "fixed_p2"]
    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for row in controller_rows:
        if row["controller"] in fixed:
            grouped.setdefault((int(row["program"]), int(row["episode"]), str(row["regime"])), []).append(row)
    out: dict[str, Any] = {}
    for window_name, include in (("all_episodes", lambda e: True), ("final_quarter", lambda e: e >= FINAL_QUARTER_START)):
        out[window_name] = {}
        for regime in REGIMES:
            correlations = []
            agreements = []
            for (_, episode, row_regime), rows in grouped.items():
                if row_regime != regime or not include(episode) or len(rows) != len(fixed):
                    continue
                rows = sorted(rows, key=lambda r: fixed.index(r["controller"]))
                errors = np.asarray([float(r["error"]) for r in rows], dtype=float)
                rewards = np.asarray([float(r["reward"]) for r in rows], dtype=float)
                if float(np.std(errors)) > 0.0 and float(np.std(rewards)) > 0.0:
                    correlations.append(float(np.corrcoef(errors, -rewards)[0, 1]))
                best_error = float(np.min(errors))
                reward_maxima = np.flatnonzero(rewards == float(np.max(rewards)))
                agreements.append(bool(any(float(errors[int(i)]) == best_error for i in reward_maxima)))
            out[window_name][regime] = {
                "episodes": len(agreements),
                "correlation_mean": float(np.mean(correlations)) if correlations else None,
                "correlation_median": float(np.median(correlations)) if correlations else None,
                "finite_correlations": len(correlations),
                "best_error_is_best_reward_rate": float(np.mean(agreements)) if agreements else 0.0,
            }
    return out


def episode_integrity_diagnostics(episode_rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    if episode_rows is None:
        return {"episode_rows_available": False}
    scales = []
    nonfinite = 0
    fallbacks = 0
    max_draws = 0
    for row in episode_rows:
        fallbacks += int(bool(row.get("coefficient_fallback")))
        max_draws = max(max_draws, int(row.get("coefficient_draws", 0)))
        for policy in row.get("policies", {}).values():
            scale = float(policy.get("validation_signal_scale", float("nan")))
            scales.append(scale)
            nonfinite += int(not np.isfinite(scale) or not np.isfinite(float(policy.get("error", float("nan")))) or not np.isfinite(float(policy.get("reward", float("nan")))))
    finite_scales = [scale for scale in scales if np.isfinite(scale)]
    return {
        "episode_rows_available": True,
        "episode_rows": len(episode_rows),
        "coefficient_fallbacks": int(fallbacks),
        "max_coefficient_draws": int(max_draws),
        "nonfinite_policy_metrics": int(nonfinite),
        "min_validation_signal_scale": float(np.min(finite_scales)) if finite_scales else None,
        "degenerate_validation_scales": int(sum(scale <= 1e-10 for scale in finite_scales)),
    }


def analyze(controller_rows: list[dict[str, Any]], schedule: list[str], episode_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    final = program_error_table(controller_rows, True)
    cumulative = program_error_table(controller_rows, False)
    feedback = stratified_bootstrap_differences(final["fixed_p1"], final["meta_epsilon"], schedule)
    learning = stratified_bootstrap_differences(final["uniform_random"], final["meta_epsilon"], schedule)
    simple_control = stratified_bootstrap_differences(final["sweep_then_greedy"], final["meta_epsilon"], schedule)
    if feedback["decision"] == "PASS" and learning["decision"] == "PASS":
        overall = "PASS"
    elif feedback["decision"] == "FAIL" or learning["decision"] == "FAIL":
        overall = "FAIL"
    else:
        overall = "INCONCLUSIVE"
    per_regime = {}
    for regime in REGIMES:
        idx = [p for p, r in enumerate(schedule) if r == regime]
        per_regime[regime] = {
            "programs": len(idx),
            "final_errors": {c: float(np.mean([final[c][p] for p in idx])) for c in CONTROLLERS},
            "fixed_p1_minus_meta": float(np.mean([final["fixed_p1"][p] - final["meta_epsilon"][p] for p in idx])),
            "uniform_minus_meta": float(np.mean([final["uniform_random"][p] - final["meta_epsilon"][p] for p in idx])),
        }
    labels = []
    best_fixed = min(("fixed_p0", "fixed_p05", "fixed_p1", "fixed_p2"), key=lambda c: np.mean(list(final[c].values())))
    if np.mean(list(final[best_fixed].values())) < np.mean(list(final["meta_epsilon"].values())):
        labels.append("FIXED_POLICY_DOMINATES")
    if np.mean(list(final["sweep_then_greedy"].values())) <= np.mean(list(final["meta_epsilon"].values())):
        labels.append("NO_EXPLORATION_VALUE")
    if np.mean(list(cumulative["meta_epsilon"].values())) > np.mean(list(cumulative["fixed_p1"].values())):
        labels.append("LEARNING_COST_DOMINATES")
    return {
        "analysis_type": "mzib4_crl_official_analysis",
        "protocol_version": PROTOCOL_VERSION,
        "decision": overall,
        "primary": {"fixed_p1_minus_meta": feedback, "uniform_minus_meta": learning},
        "final_errors": {c: float(np.mean(list(final[c].values()))) for c in CONTROLLERS},
        "cumulative_errors": {c: float(np.mean(list(cumulative[c].values()))) for c in CONTROLLERS},
        "per_regime": per_regime,
        "secondary": {
            "sweep_then_greedy_minus_meta": simple_control,
            "oracle_gaps": {
                "meta_minus_oracle_best_fixed": float(np.mean([final["meta_epsilon"][p] - final["oracle_best_fixed"][p] for p in final["meta_epsilon"]])),
                "meta_minus_oracle_per_episode": float(np.mean([final["meta_epsilon"][p] - final["oracle_per_episode"][p] for p in final["meta_epsilon"]])),
            },
            **controller_selection_diagnostics(controller_rows, schedule),
            "reward_error_alignment": reward_error_alignment_diagnostics(controller_rows),
            "episode_integrity": episode_integrity_diagnostics(episode_rows),
        },
        "labels": labels,
        "margin": PRACTICAL_MARGIN,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_ANALYSIS_SEED,
    }


def metadata(root: str, phase: str) -> dict[str, Any]:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent, text=True).strip()
    except Exception:
        revision = "unknown"
    return {
        "row_type": "metadata",
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "phase": phase,
        "programs": program_count(phase),
        "episodes_per_program": EPISODES_PER_PROGRAM,
        "final_quarter_start": FINAL_QUARTER_START,
        "regimes": list(REGIMES),
        "regime_sigma": REGIME_SIGMA,
        **power_digest_metadata(),
        "budget": BUDGET,
        "initial_queries": INITIAL_QUERIES,
        "candidate_count": CANDIDATE_COUNT,
        "validation_count": VALIDATION_COUNT,
        "feedback_count": FEEDBACK_COUNT,
        "practical_margin": PRACTICAL_MARGIN,
        "stream_material_template": "mzib4-crl-stream-v1|{root}|{phase_id}|{program}|{episode}|{stream_id}|{index}",
        "global_stream_material_template": "mzib4-crl-global-v1|{root}|{phase_id}|{stream}",
        "stream_ids": STREAM_IDS,
        "phase_ids": PHASE_IDS,
        "module_sha256": bytes_digest(Path(__file__).resolve().read_bytes()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "openblas": openblas_runtime_info(),
        "threadpoolctl_version": threadpoolctl.__version__,
        "platform": platform.platform(),
        "git_revision": revision,
        "root_commitment_sha256": hashlib.sha256(str(root).encode()).hexdigest(),
    }


def write_jsonl_gz_no_overwrite(rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    if os.path.lexists(output):
        raise FileExistsError(str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=output.name + ".", dir=str(output.parent))
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
                for row in rows:
                    gz.write((canonical_json(row) + "\n").encode())
        os.link(tmp, output)
    finally:
        Path(tmp).unlink(missing_ok=True)
    data = output.read_bytes()
    return {"path": str(output), "compressed_bytes": len(data), "compressed_sha256": bytes_digest(data), "rows": len(rows)}


def generate_evidence(root: str, phase: str, output: str, workers: int = 8) -> dict[str, Any]:
    started = time.time()
    episodes, schedule = generate_policy_episodes(root, phase, workers)
    controllers = controller_rows_from_episodes(root, phase, episodes)
    rows = [metadata(root, phase), {"row_type": "regime_schedule", "schedule_digest": canonical_digest(schedule), "programs": len(schedule)}, *episodes, *controllers]
    info = write_jsonl_gz_no_overwrite(rows, Path(output))
    elapsed = time.time() - started
    if info["compressed_bytes"] >= EVIDENCE_CAP_BYTES:
        raise RuntimeError("evidence cap exceeded")
    if elapsed >= WALL_CAP_SECONDS:
        raise RuntimeError("wall cap exceeded")
    info.update({"wall_time_seconds": elapsed, "episode_rows": len(episodes), "controller_rows": len(controllers)})
    return info


def read_evidence(path: str) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def comparable_episode_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out.pop("wall_time_seconds", None)
    return out


def split_evidence_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(rows) < 3:
        raise InvalidEvidenceError("evidence too short")
    metadata_row = rows[0]
    schedule_row = rows[1]
    episode_rows = [r for r in rows if r.get("row_type") == "episode"]
    controller_rows = [r for r in rows if r.get("record_type") == "controller_step"]
    return metadata_row, schedule_row, episode_rows, controller_rows


def validate_evidence(rows: list[dict[str, Any]], phase: str) -> bool:
    metadata_row, schedule_row, episode_rows, controller_rows = split_evidence_rows(rows)
    expected_programs = program_count(phase)
    if metadata_row.get("protocol_version") != PROTOCOL_VERSION:
        raise InvalidEvidenceError("protocol mismatch")
    if metadata_row.get("preregistration_sha256") != PREREGISTRATION_SHA256:
        raise InvalidEvidenceError("preregistration hash mismatch")
    if int(metadata_row.get("programs", -1)) != expected_programs:
        raise InvalidEvidenceError("program count metadata mismatch")
    if len(episode_rows) != expected_programs * EPISODES_PER_PROGRAM:
        raise InvalidEvidenceError("episode row count mismatch")
    if len(controller_rows) != expected_programs * EPISODES_PER_PROGRAM * len(CONTROLLERS):
        raise InvalidEvidenceError("controller row count mismatch")
    seen = set()
    regimes = []
    for row in episode_rows:
        key = (int(row["program"]), int(row["episode"]))
        if key in seen:
            raise InvalidEvidenceError("duplicate episode")
        seen.add(key)
        if sorted(row["policies"]) != sorted(POWER_NAMES.values()):
            raise InvalidEvidenceError("policy set mismatch")
        if row["regime"] not in REGIMES:
            raise InvalidEvidenceError("unknown regime")
        if len(regimes) <= int(row["program"]):
            regimes.extend([None] * (int(row["program"]) + 1 - len(regimes)))
        if regimes[int(row["program"])] is None:
            regimes[int(row["program"])] = row["regime"]
        elif regimes[int(row["program"])] != row["regime"]:
            raise InvalidEvidenceError("regime changed within program")
    if len(regimes) != expected_programs or any(r is None for r in regimes):
        raise InvalidEvidenceError("missing program regime")
    if canonical_digest(regimes) != schedule_row.get("schedule_digest"):
        raise InvalidEvidenceError("regime schedule digest mismatch")
    counts = {r: regimes.count(r) for r in REGIMES}
    if len(set(counts.values())) != 1:
        raise InvalidEvidenceError("regime programs are not balanced")
    controller_seen = set()
    for row in controller_rows:
        key = (int(row["program"]), int(row["episode"]), row["controller"])
        if key in controller_seen:
            raise InvalidEvidenceError("duplicate controller row")
        controller_seen.add(key)
        if row["controller"] not in CONTROLLERS:
            raise InvalidEvidenceError("unknown controller")
        if row["semantic_policy"] not in POWER_NAMES.values():
            raise InvalidEvidenceError("unknown semantic policy")
        for field in ("reward", "error"):
            if not np.isfinite(float(row[field])):
                raise InvalidEvidenceError("nonfinite controller value")
    if len(controller_seen) != len(controller_rows):
        raise InvalidEvidenceError("missing controller rows")
    return True


def replay_episode_rows(root: str, phase: str, expected: list[dict[str, Any]], workers: int = 8) -> tuple[bool, int]:
    schedule = regime_schedule(root, phase)
    tasks = [(root, phase, int(r["program"]), int(r["episode"]), schedule[int(r["program"])]) for r in expected]
    with Pool(int(workers)) as pool:
        regenerated = pool.map(run_episode, tasks, chunksize=1)
    regenerated.sort(key=lambda r: (int(r["program"]), int(r["episode"])))
    expected_sorted = sorted(expected, key=lambda r: (int(r["program"]), int(r["episode"])))
    mismatches = 0
    for old, new in zip(expected_sorted, regenerated):
        if canonical_json(comparable_episode_row(old)) != canonical_json(comparable_episode_row(new)):
            mismatches += 1
    return mismatches == 0, mismatches


def replay_controller_rows(root: str, phase: str, episode_rows: list[dict[str, Any]], expected_controller_rows: list[dict[str, Any]]) -> tuple[bool, int]:
    regenerated = controller_rows_from_episodes(root, phase, episode_rows)
    old = sorted(expected_controller_rows, key=lambda r: (r["program"], r["episode"], r["controller"]))
    new = sorted(regenerated, key=lambda r: (r["program"], r["episode"], r["controller"]))
    mismatches = sum(1 for a, b in zip(old, new) if canonical_json(a) != canonical_json(b))
    mismatches += abs(len(old) - len(new))
    return mismatches == 0, mismatches


def replay_evidence(root: str, phase: str, path: str, workers: int = 8) -> dict[str, Any]:
    rows = read_evidence(path)
    validate_evidence(rows, phase)
    _, _, episode_rows, controller_rows = split_evidence_rows(rows)
    ep_ok, ep_mismatch = replay_episode_rows(root, phase, episode_rows, workers)
    ctrl_ok, ctrl_mismatch = replay_controller_rows(root, phase, episode_rows, controller_rows)
    schedule = regime_schedule(root, phase)
    analysis = analyze(controller_rows, schedule, episode_rows)
    exact = ep_ok and ctrl_ok
    return {
        "replay_type": "mzib4_crl_replay",
        "evidence_path": str(path),
        "phase": phase,
        "episodes_exact": ep_ok,
        "episode_mismatches": ep_mismatch,
        "controllers_exact": ctrl_ok,
        "controller_mismatches": ctrl_mismatch,
        "analysis_sha256": canonical_digest(analysis),
        "decision": analysis["decision"] if exact else "INVALID",
    }


def schedule_from_episode_rows(episode_rows: list[dict[str, Any]], programs: int) -> list[str]:
    schedule: list[str | None] = [None] * programs
    for row in episode_rows:
        p = int(row["program"])
        if schedule[p] is None:
            schedule[p] = row["regime"]
        elif schedule[p] != row["regime"]:
            raise InvalidEvidenceError("regime changed within program")
    if any(x is None for x in schedule):
        raise InvalidEvidenceError("missing program episodes")
    return [str(x) for x in schedule]


def analyze_evidence(path: str, phase: str) -> dict[str, Any]:
    rows = read_evidence(path)
    validate_evidence(rows, phase)
    _, _, episode_rows, controller_rows = split_evidence_rows(rows)
    schedule = schedule_from_episode_rows(episode_rows, program_count(phase))
    return analyze(controller_rows, schedule, episode_rows)


def require_pinned_openblas() -> None:
    info = openblas_runtime_info()
    if not pinned_openblas_ok(info):
        raise RuntimeError(f"MZIB-4 requires active OpenBLAS Nehalem with one thread and exactly one backend; got {info}")
