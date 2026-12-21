"""MZIB-5 cross-program research-policy transfer benchmark primitives.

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

PROTOCOL_VERSION = "MZIB5-XPT-SCIENCE-v1.0"
PREREGISTRATION_SHA256 = "c752d71d3dbfae6ca181d629e489497be35da52738df578717ad3124ca9c14d5"
TRAINING_ROOT = "mzib5-xpt-training-root-v1"
DEVELOPMENT_ROOT = "mzib5-xpt-development-root-v1"
BOOTSTRAP_ANALYSIS_SEED = 2026122405
BOOTSTRAP_DRAWS = 20000
PRACTICAL_MARGIN = 0.005
EVIDENCE_CAP_BYTES = 100 * 1024 * 1024
WALL_CAP_SECONDS = 3 * 60 * 60

VALIDATION_PROGRAMS = 128
DEVELOPMENT_PROGRAMS = 16
TRAINING_PROGRAMS = 64
EPISODES_PER_PROGRAM = 192
FINAL_QUARTER_START = 144
FIRST_QUARTER_END = 48
VALIDATION_COUNT = 256
FEEDBACK_COUNT = 1024
EPSILON = 0.10

REGIMES = ("correct_gaussian", "heavytail_noise", "misspecified_mean", "low_noise_correct")
REGIME_SIGMA = {"correct_gaussian": 0.35, "heavytail_noise": 0.35, "misspecified_mean": 0.35, "low_noise_correct": 0.10}
POWERS = (0.0, 0.5, 1.0, 2.0)
POWER_NAMES = {0.0: "p0", 0.5: "p05", 1.0: "p1", 2.0: "p2"}
CONTROLLERS = (
    "uniform_random",
    "sweep_then_greedy",
    "within_epsilon",
    "latent_mixture_transfer",
    "placebo_mixture_transfer",
    "fixed_p0",
    "fixed_p05",
    "fixed_p1",
    "fixed_p2",
    "oracle_best_fixed",
    "oracle_per_episode",
)
PHASE_IDS = {"training": 1, "development": 2, "validation": 3}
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
    "training_arm_order": 10,
    "uniform_choices": 11,
    "epsilon_exploration": 12,
    "placebo_arm_permutation": 13,
}


class InvalidEvidenceError(ValueError):
    pass


def stream_seed(root: str, phase: str | int, program: int, episode: int, stream: str, index: int = 0) -> int:
    phase_id = PHASE_IDS[phase] if isinstance(phase, str) else int(phase)
    material = "|".join([
        "mzib5-xpt-stream-v1",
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
        "mzib5-xpt-stream-v1",
        str(root),
        str(PHASE_IDS[phase]),
        str(int(program)),
        str(int(episode)),
        str(STREAM_IDS[stream]),
        str(int(index)),
    ])
    return hashlib.sha256(material.encode()).hexdigest()


def global_stream_seed(root: str, phase: str, stream: str) -> int:
    material = "|".join(["mzib5-xpt-global-v1", str(root), str(PHASE_IDS[phase]), stream])
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "little")


def global_rng(root: str, phase: str, stream: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(global_stream_seed(root, phase, stream)))


def program_count(phase: str) -> int:
    return {"training": TRAINING_PROGRAMS, "development": DEVELOPMENT_PROGRAMS, "validation": VALIDATION_PROGRAMS}[phase]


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


def training_arm_order(root: str, program: int) -> np.ndarray:
    base = np.tile(np.arange(len(POWERS)), EPISODES_PER_PROGRAM // len(POWERS))
    order = stream_rng(root, "training", program, 0, "training_arm_order").permutation(EPISODES_PER_PROGRAM)
    return np.asarray(base[order], dtype=int)


def placebo_permutation(root: str, program: int) -> np.ndarray:
    return np.asarray(stream_rng(root, "training", program, 0, "placebo_arm_permutation").permutation(len(POWERS)), dtype=int)


def uniform_arm_draw(root: str, phase: str, program: int, episode: int) -> int:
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
        u, random_arm = exploration
        if u < EPSILON:
            return int(random_arm), True
        return exploit, False

    def observe(self, arm: int, reward: float) -> None:
        self.counts[int(arm)] += 1
        self.sums[int(arm)] += float(reward)


def normalized_component_weights(logq: np.ndarray) -> np.ndarray:
    vals = np.asarray(logq, dtype=float)
    if not np.all(np.isfinite(vals)):
        raise FloatingPointError("nonfinite component log weight")
    w = np.exp(vals - float(np.max(vals)))
    total = float(np.sum(w))
    if not np.isfinite(total) or total <= 0.0:
        raise FloatingPointError("degenerate component weight normalization")
    return w / total


class LatentMixtureController:
    def __init__(self, params: dict[str, np.ndarray]):
        self.pi = np.asarray(params["pi"], dtype=float)
        self.mu = np.asarray(params["mu"], dtype=float)
        self.sig = np.asarray(params["sig"], dtype=float)
        if self.pi.shape != (4,) or self.mu.shape != (4, 4) or self.sig.shape != (4, 4):
            raise ValueError("transfer parameter shape mismatch")
        if np.any(self.pi <= 0.0) or np.any(self.sig <= 0.0) or not np.all(np.isfinite(self.mu)):
            raise ValueError("invalid transfer parameters")
        self.logq = np.log(self.pi)

    def choose(self) -> tuple[int, np.ndarray, np.ndarray]:
        q = normalized_component_weights(self.logq)
        expected = q @ self.mu
        return int(np.argmax(expected)), q, expected

    def observe(self, arm: int, reward: float) -> None:
        a = int(arm)
        self.logq = self.logq - 0.5 * (np.log(2.0 * np.pi * self.sig[:, a]) + ((float(reward) - self.mu[:, a]) ** 2) / self.sig[:, a])


def training_interaction_rows(root: str, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    arms = [POWER_NAMES[p] for p in POWERS]
    for program in range(program_count("training")):
        order = training_arm_order(root, program)
        eps = sorted([r for r in episodes if int(r["program"]) == program], key=lambda r: int(r["episode"]))
        if len(eps) != EPISODES_PER_PROGRAM:
            raise ValueError("training episode count mismatch")
        for ep in eps:
            e = int(ep["episode"])
            arm = int(order[e])
            pname = arms[arm]
            rows.append({
                "row_type": "training_interaction",
                "program": program,
                "episode": e,
                "regime": ep["regime"],
                "semantic_arm": int(arm),
                "semantic_policy": pname,
                "reward": float(ep["policies"][pname]["reward"]),
                "error": float(ep["policies"][pname]["error"]),
            })
    return rows


def fit_transfer_parameters(training_rows: list[dict[str, Any]], root: str, placebo: bool = False) -> dict[str, np.ndarray]:
    programs = sorted({int(r["program"]) for r in training_rows})
    if programs != list(range(program_count("training"))):
        raise InvalidEvidenceError("training program set mismatch")
    means: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    zs: list[float] = []
    for program in programs:
        perm = placebo_permutation(root, program) if placebo else np.arange(len(POWERS))
        vals: list[list[float]] = [[] for _ in POWERS]
        rows = [r for r in training_rows if int(r["program"]) == program]
        if len(rows) != EPISODES_PER_PROGRAM:
            raise InvalidEvidenceError("training interaction count mismatch")
        for row in rows:
            true_arm = int(row["semantic_arm"])
            fit_arm = int(perm[true_arm])
            vals[fit_arm].append(float(row["reward"]))
        mean = np.zeros(len(POWERS))
        var = np.zeros(len(POWERS))
        for a in range(len(POWERS)):
            if len(vals[a]) != EPISODES_PER_PROGRAM // len(POWERS):
                raise InvalidEvidenceError("training arm count is not exactly balanced")
            mean[a] = float(np.mean(vals[a]))
            var[a] = float(np.var(vals[a], ddof=1))
        means.append(mean)
        variances.append(var)
        zs.append(float(np.mean(mean)))
    z = np.asarray(zs, dtype=float)
    n = len(z)
    order = np.argsort(z)
    centers = np.asarray([z[order[min(n - 1, int((k + 0.5) * n / 4))]] for k in range(4)], dtype=float)
    assignments = None
    for _ in range(100):
        distances = np.abs(z[:, None] - centers[None, :])
        assignments = np.argmin(distances, axis=1)
        updated = centers.copy()
        for k in range(4):
            if not np.any(assignments == k):
                raise FloatingPointError("empty transfer centroid component")
            updated[k] = float(np.mean(z[assignments == k]))
        centers = updated
    distances = np.abs(z[:, None] - centers[None, :])
    assignments = np.argmin(distances, axis=1)
    pi = np.zeros(4)
    mu = np.zeros((4, len(POWERS)))
    sig = np.zeros((4, len(POWERS)))
    for k in range(4):
        idx = np.flatnonzero(assignments == k)
        nk = len(idx)
        if nk == 0:
            raise FloatingPointError("empty final transfer centroid component")
        pi[k] = float(nk / n)
        for a in range(len(POWERS)):
            vals = np.asarray([means[int(i)][a] for i in idx], dtype=float)
            vv = np.asarray([variances[int(i)][a] for i in idx], dtype=float)
            mu[k, a] = float(np.mean(vals))
            within = float(np.mean(vv))
            between = float(np.var(vals, ddof=1)) if nk > 1 else within
            sig[k, a] = within + between
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(pi)) or not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sig)) or np.any(sig <= 0.0):
        raise FloatingPointError("invalid transfer fit")
    return {"pi": pi, "mu": mu, "sig": sig, "centroids": centers, "assignments": assignments.astype(int), "z": z}


def transfer_fit_row(params: dict[str, np.ndarray], placebo: bool, training_rows: list[dict[str, Any]]) -> dict[str, Any]:
    serial = {"pi": params["pi"].tolist(), "mu": params["mu"].tolist(), "sig": params["sig"].tolist(), "centroids": params["centroids"].tolist()}
    return {
        "row_type": "transfer_fit",
        "placebo": bool(placebo),
        "parameters": serial,
        "parameter_sha256": canonical_digest(serial),
        "centroid_assignments": [int(x) for x in params["assignments"]],
        "training_rows": len(training_rows),
        "training_error_mean": float(np.mean([float(r["error"]) for r in training_rows])),
    }


def params_from_fit_row(row: dict[str, Any]) -> dict[str, np.ndarray]:
    par = row["parameters"]
    return {"pi": np.asarray(par["pi"], dtype=float), "mu": np.asarray(par["mu"], dtype=float), "sig": np.asarray(par["sig"], dtype=float)}


def simulate_program_controllers(root: str, phase: str, program: int, episodes: list[dict[str, Any]], transfer_params: dict[str, np.ndarray], placebo_params: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    ordered = sorted(episodes, key=lambda r: int(r["episode"]))
    if len(ordered) != EPISODES_PER_PROGRAM:
        raise ValueError("program episode count mismatch")
    arms = [POWER_NAMES[p] for p in POWERS]
    arm_index = {pname: i for i, pname in enumerate(arms)}
    means = {pname: float(np.mean([float(ep["policies"][pname]["error"]) for ep in ordered])) for pname in arms}
    oracle_fixed = min(arms, key=lambda p: (means[p], arm_index[p]))
    learners = {"sweep_then_greedy": EmpiricalMeanLearner(False), "within_epsilon": EmpiricalMeanLearner(True)}
    mixture = {"latent_mixture_transfer": LatentMixtureController(transfer_params), "placebo_mixture_transfer": LatentMixtureController(placebo_params)}
    rows: list[dict[str, Any]] = []
    for ep in ordered:
        e = int(ep["episode"])
        errs = {p: float(ep["policies"][p]["error"]) for p in arms}
        rews = {p: float(ep["policies"][p]["reward"]) for p in arms}
        choices: dict[str, tuple[int, bool, list[float] | None, list[float] | None]] = {}
        choices["uniform_random"] = (uniform_arm_draw(root, phase, program, e), True, None, None)
        for cname, learner in learners.items():
            exploration = epsilon_draws(root, phase, program, e) if cname == "within_epsilon" and e >= len(POWERS) else None
            arm, explored = learner.choose(e, exploration)
            choices[cname] = (arm, explored, None, None)
        for cname, controller in mixture.items():
            arm, q, expected = controller.choose()
            choices[cname] = (arm, False, [float(x) for x in q], [float(x) for x in expected])
        controller_rows: dict[str, dict[str, Any]] = {}
        for cname in ("uniform_random", "sweep_then_greedy", "within_epsilon", "latent_mixture_transfer", "placebo_mixture_transfer"):
            arm, explored, q, expected = choices[cname]
            pname = arms[arm]
            reward = rews[pname]
            if cname in learners:
                learners[cname].observe(arm, reward)
            if cname in mixture:
                mixture[cname].observe(arm, reward)
            row = {"semantic_arm": int(arm), "semantic_policy": pname, "reward": float(reward), "error": errs[pname], "explored": bool(explored)}
            if q is not None:
                row["component_weights"] = q
                row["expected_rewards"] = expected
                row["component_weights_after"] = [float(x) for x in normalized_component_weights(mixture[cname].logq)]
            controller_rows[cname] = row
        for power in POWERS:
            pname = POWER_NAMES[power]
            controller_rows["fixed_" + pname] = {"semantic_arm": arm_index[pname], "semantic_policy": pname, "reward": rews[pname], "error": errs[pname], "explored": False}
        best_episode = min(arms, key=lambda p: (errs[p], arm_index[p]))
        for pname, cname in ((oracle_fixed, "oracle_best_fixed"), (best_episode, "oracle_per_episode")):
            controller_rows[cname] = {"semantic_arm": arm_index[pname], "semantic_policy": pname, "reward": rews[pname], "error": errs[pname], "explored": False}
        for cname in CONTROLLERS:
            rows.append({"record_type": "controller_step", "program": int(program), "episode": e, "regime": ep["regime"], "controller": cname, **controller_rows[cname]})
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


def controller_rows_from_episodes(root: str, phase: str, episodes: list[dict[str, Any]], transfer_params: dict[str, np.ndarray], placebo_params: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for program in range(program_count(phase)):
        eps = [r for r in episodes if int(r["program"]) == program]
        rows.extend(simulate_program_controllers(root, phase, program, eps, transfer_params, placebo_params))
    return rows


def window_include(window: str):
    if window == "first_quarter":
        return lambda e: int(e) < FIRST_QUARTER_END
    if window == "final_quarter":
        return lambda e: int(e) >= FINAL_QUARTER_START
    if window == "all_episodes":
        return lambda e: True
    raise ValueError(window)


def program_error_table(controller_rows: list[dict[str, Any]], window: str = "first_quarter") -> dict[str, dict[int, float]]:
    include = window_include(window)
    sums: dict[str, dict[int, float]] = {c: {} for c in CONTROLLERS}
    counts: dict[str, dict[int, int]] = {c: {} for c in CONTROLLERS}
    for row in controller_rows:
        if not include(row["episode"]):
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
    windows = {"all_episodes": lambda e: True, "first_quarter": lambda e: int(e) < FIRST_QUARTER_END, "final_quarter": lambda e: int(e) >= FINAL_QUARTER_START}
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
    for window_name, include in (("all_episodes", lambda e: True), ("first_quarter", lambda e: e < FIRST_QUARTER_END), ("final_quarter", lambda e: e >= FINAL_QUARTER_START)):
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


def summarize_mixture_posterior_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    entropies = []
    maxima = []
    component_ties = 0
    action_ties = 0
    final_max = []
    final_entropy = []
    final_weights: dict[int, list[list[float]]] = {}
    final_dominant: dict[str, int] = {str(k): 0 for k in range(len(POWERS))}
    action_counts = {pname: 0 for pname in POWER_NAMES.values()}
    by_episode: dict[int, list[np.ndarray]] = {}
    for row in rows:
        q = np.asarray(row.get("component_weights", []), dtype=float)
        qa = np.asarray(row.get("component_weights_after", []), dtype=float)
        expected = np.asarray(row.get("expected_rewards", []), dtype=float)
        if len(q) != 4 or len(qa) != 4 or len(expected) != 4:
            raise InvalidEvidenceError("missing mixture posterior diagnostics")
        episode = int(row["episode"])
        by_episode.setdefault(episode, []).append(q)
        entropies.append(float(-np.sum(q * np.log(np.maximum(q, 1e-300)))))
        maxima.append(float(np.max(q)))
        component_ties += int(np.sum(q == np.max(q)) > 1)
        action_ties += int(np.sum(expected == np.max(expected)) > 1)
        action_counts[str(row["semantic_policy"])] += 1
        if episode == EPISODES_PER_PROGRAM - 1:
            program = int(row["program"])
            final_weights.setdefault(program, []).append([float(x) for x in qa])
            final_max.append(float(np.max(qa)))
            final_entropy.append(float(-np.sum(qa * np.log(np.maximum(qa, 1e-300)))))
            final_dominant[str(int(np.argmax(qa)))] += 1
    path = []
    for episode in sorted(by_episode):
        path.append([float(x) for x in np.mean(np.asarray(by_episode[episode], dtype=float), axis=0)])
    final_by_program = {str(program): weights[0] for program, weights in sorted(final_weights.items())}
    final_matrix = np.asarray(list(final_by_program.values()), dtype=float) if final_by_program else np.empty((0, len(POWERS)))
    return {
        "rows": len(rows),
        "weight_entropy_mean": float(np.mean(entropies)) if entropies else None,
        "weight_entropy_median": float(np.median(entropies)) if entropies else None,
        "max_weight_mean": float(np.mean(maxima)) if maxima else None,
        "final_max_weight_mean": float(np.mean(final_max)) if final_max else None,
        "final_weight_entropy_mean": float(np.mean(final_entropy)) if final_entropy else None,
        "exact_component_weight_ties": int(component_ties),
        "exact_expected_action_ties": int(action_ties),
        "mean_component_weight_path": path,
        "final_component_weights_by_program": final_by_program,
        "final_component_weights_mean": [float(x) for x in np.mean(final_matrix, axis=0)] if len(final_matrix) else None,
        "final_component_weights_median": [float(x) for x in np.median(final_matrix, axis=0)] if len(final_matrix) else None,
        "final_dominant_component_counts": final_dominant,
        "semantic_action_counts": action_counts,
    }


def posterior_diagnostics(controller_rows: list[dict[str, Any]], schedule: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cname in ("latent_mixture_transfer", "placebo_mixture_transfer"):
        rows = [r for r in controller_rows if r["controller"] == cname]
        summary = summarize_mixture_posterior_rows(rows)
        by_regime = {}
        for regime in REGIMES:
            programs = {p for p, r in enumerate(schedule) if r == regime}
            regime_rows = [r for r in rows if int(r["program"]) in programs]
            by_regime[regime] = summarize_mixture_posterior_rows(regime_rows)
        summary["by_regime"] = by_regime
        out[cname] = summary
    return out


def analyze(controller_rows: list[dict[str, Any]], schedule: list[str], episode_rows: list[dict[str, Any]] | None = None, fit_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    first = program_error_table(controller_rows, "first_quarter")
    final = program_error_table(controller_rows, "final_quarter")
    cumulative = program_error_table(controller_rows, "all_episodes")
    transfer = "latent_mixture_transfer"
    primary = {
        "within_epsilon_minus_transfer": stratified_bootstrap_differences(first["within_epsilon"], first[transfer], schedule),
        "fixed_p1_minus_transfer": stratified_bootstrap_differences(first["fixed_p1"], first[transfer], schedule),
        "placebo_minus_transfer": stratified_bootstrap_differences(first["placebo_mixture_transfer"], first[transfer], schedule),
    }
    if all(x["decision"] == "PASS" for x in primary.values()):
        overall = "PASS"
    elif any(x["decision"] == "FAIL" for x in primary.values()):
        overall = "FAIL"
    else:
        overall = "INCONCLUSIVE"
    per_regime = {}
    for regime in REGIMES:
        idx = [p for p, r in enumerate(schedule) if r == regime]
        per_regime[regime] = {
            "programs": len(idx),
            "first_quarter_errors": {c: float(np.mean([first[c][p] for p in idx])) for c in CONTROLLERS},
            "within_minus_transfer": float(np.mean([first["within_epsilon"][p] - first[transfer][p] for p in idx])),
            "fixed_p1_minus_transfer": float(np.mean([first["fixed_p1"][p] - first[transfer][p] for p in idx])),
            "placebo_minus_transfer": float(np.mean([first["placebo_mixture_transfer"][p] - first[transfer][p] for p in idx])),
        }
    labels = []
    best_fixed = min(("fixed_p0", "fixed_p05", "fixed_p1", "fixed_p2"), key=lambda c: np.mean(list(first[c].values())))
    if np.mean(list(first[best_fixed].values())) < np.mean(list(first[transfer].values())):
        labels.append("FIXED_POLICY_DOMINATES")
    if np.mean(list(first["placebo_mixture_transfer"].values())) <= np.mean(list(first[transfer].values())):
        labels.append("PLACEBO_NOT_SEPARATED")
    if np.mean(list(first["within_epsilon"].values())) <= np.mean(list(first[transfer].values())):
        labels.append("NO_TRANSFER_VALUE")
    regime_signs = [per_regime[r]["within_minus_transfer"] for r in REGIMES]
    if any(x > 0.0 for x in regime_signs) and any(x < 0.0 for x in regime_signs):
        labels.append("REGIME_DEPENDENT")
    if np.mean(list(final[transfer].values())) >= np.mean(list(final["within_epsilon"].values())) and np.mean(list(first[transfer].values())) < np.mean(list(first["within_epsilon"].values())):
        labels.append("EARLY_ONLY_EFFECT")
    fit_summary = {}
    amortization = {}
    if fit_rows:
        for row in fit_rows:
            fit_summary["placebo" if row.get("placebo") else "real"] = {
                "parameter_sha256": row.get("parameter_sha256"),
                "training_rows": row.get("training_rows"),
                "training_error_mean": row.get("training_error_mean"),
            }
        real_row = next((r for r in fit_rows if not r.get("placebo")), None)
        if real_row is not None and real_row.get("training_error_mean") is not None:
            training_total_error = float(real_row["training_error_mean"]) * float(real_row["training_rows"])
            validation_programs = len(first[transfer])
            first_benefit_per_episode = float(np.mean([first["within_epsilon"][p] - first[transfer][p] for p in first[transfer]]))
            first_benefit_total = first_benefit_per_episode * FIRST_QUARTER_END * validation_programs
            cumulative_benefit_per_episode = float(np.mean([cumulative["within_epsilon"][p] - cumulative[transfer][p] for p in cumulative[transfer]]))
            cumulative_benefit_total = cumulative_benefit_per_episode * EPISODES_PER_PROGRAM * validation_programs
            amortization = {
                "training_total_error_units": training_total_error,
                "first_quarter_transfer_benefit_error_units": first_benefit_total,
                "all_episode_transfer_benefit_error_units": cumulative_benefit_total,
                "first_quarter_benefit_over_training_cost": float(first_benefit_total / training_total_error) if training_total_error > 0.0 else None,
                "all_episode_benefit_over_training_cost": float(cumulative_benefit_total / training_total_error) if training_total_error > 0.0 else None,
                "interpretation": "normalized synthetic error units only; non-primary diagnostic, not a real time or dollar cost",
            }
            if training_total_error > first_benefit_total:
                labels.append("TRAINING_COST_DOMINATES")
    return {
        "analysis_type": "mzib5_xpt_official_analysis",
        "protocol_version": PROTOCOL_VERSION,
        "decision": overall,
        "primary": primary,
        "first_quarter_errors": {c: float(np.mean(list(first[c].values()))) for c in CONTROLLERS},
        "final_quarter_errors": {c: float(np.mean(list(final[c].values()))) for c in CONTROLLERS},
        "cumulative_errors": {c: float(np.mean(list(cumulative[c].values()))) for c in CONTROLLERS},
        "per_regime": per_regime,
        "secondary": {
            "uniform_minus_transfer": stratified_bootstrap_differences(first["uniform_random"], first[transfer], schedule),
            "sweep_then_greedy_minus_transfer": stratified_bootstrap_differences(first["sweep_then_greedy"], first[transfer], schedule),
            "oracle_gaps": {
                "transfer_minus_oracle_best_fixed": float(np.mean([first[transfer][p] - first["oracle_best_fixed"][p] for p in first[transfer]])),
                "transfer_minus_oracle_per_episode": float(np.mean([first[transfer][p] - first["oracle_per_episode"][p] for p in first[transfer]])),
            },
            **controller_selection_diagnostics(controller_rows, schedule),
            "posterior_diagnostics": posterior_diagnostics(controller_rows, schedule),
            "reward_error_alignment": reward_error_alignment_diagnostics(controller_rows),
            "episode_integrity": episode_integrity_diagnostics(episode_rows),
            "transfer_fit": fit_summary,
            "training_cost_amortization": amortization,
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
        "first_quarter_end": FIRST_QUARTER_END,
        "training_root_public": TRAINING_ROOT,
        "regimes": list(REGIMES),
        "regime_sigma": REGIME_SIGMA,
        **power_digest_metadata(),
        "budget": BUDGET,
        "initial_queries": INITIAL_QUERIES,
        "candidate_count": CANDIDATE_COUNT,
        "validation_count": VALIDATION_COUNT,
        "feedback_count": FEEDBACK_COUNT,
        "practical_margin": PRACTICAL_MARGIN,
        "stream_material_template": "mzib5-xpt-stream-v1|{root}|{phase_id}|{program}|{episode}|{stream_id}|{index}",
        "global_stream_material_template": "mzib5-xpt-global-v1|{root}|{phase_id}|{stream}",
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


def extract_fit_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("row_type") == "transfer_fit"]


def validate_fit_rows(fit_rows: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    if len(fit_rows) != 2 or sorted(bool(r.get("placebo")) for r in fit_rows) != [False, True]:
        raise InvalidEvidenceError("exactly one real and one placebo transfer fit required")
    out = {}
    for row in fit_rows:
        serial = row.get("parameters")
        if canonical_digest(serial) != row.get("parameter_sha256"):
            raise InvalidEvidenceError("transfer parameter hash mismatch")
        out[bool(row.get("placebo"))] = params_from_fit_row(row)
    return out[False], out[True]


def generate_training_evidence(root: str, output: str, workers: int = 8) -> dict[str, Any]:
    started = time.time()
    episodes, schedule = generate_policy_episodes(root, "training", workers)
    interactions = training_interaction_rows(root, episodes)
    real = fit_transfer_parameters(interactions, root, False)
    placebo = fit_transfer_parameters(interactions, root, True)
    fit_rows = [transfer_fit_row(real, False, interactions), transfer_fit_row(placebo, True, interactions)]
    rows = [metadata(root, "training"), {"row_type": "regime_schedule", "schedule_digest": canonical_digest(schedule), "programs": len(schedule)}, *fit_rows, *episodes, *interactions]
    info = write_jsonl_gz_no_overwrite(rows, Path(output))
    elapsed = time.time() - started
    if info["compressed_bytes"] >= EVIDENCE_CAP_BYTES:
        raise RuntimeError("evidence cap exceeded")
    if elapsed >= WALL_CAP_SECONDS:
        raise RuntimeError("wall cap exceeded")
    info.update({"wall_time_seconds": elapsed, "episode_rows": len(episodes), "training_interaction_rows": len(interactions), "real_transfer_sha256": fit_rows[0]["parameter_sha256"], "placebo_transfer_sha256": fit_rows[1]["parameter_sha256"]})
    return info


def generate_controller_evidence(root: str, phase: str, output: str, training_evidence_path: str, workers: int = 8) -> dict[str, Any]:
    if phase not in ("development", "validation"):
        raise ValueError("controller evidence phase must be development or validation")
    started = time.time()
    training_rows = read_evidence(training_evidence_path)
    validate_training_evidence(training_rows)
    fit_rows = extract_fit_rows(training_rows)
    transfer_params, placebo_params = validate_fit_rows(fit_rows)
    episodes, schedule = generate_policy_episodes(root, phase, workers)
    controllers = controller_rows_from_episodes(root, phase, episodes, transfer_params, placebo_params)
    rows = [metadata(root, phase), {"row_type": "regime_schedule", "schedule_digest": canonical_digest(schedule), "programs": len(schedule)}, *fit_rows, *episodes, *controllers]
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


def validate_episode_structure(episode_rows: list[dict[str, Any]], expected_programs: int, schedule_row: dict[str, Any]) -> list[str]:
    seen = set()
    regimes: list[str | None] = []
    for row in episode_rows:
        key = (int(row["program"]), int(row["episode"]))
        if key in seen:
            raise InvalidEvidenceError("duplicate episode")
        seen.add(key)
        if sorted(row["policies"]) != sorted(POWER_NAMES.values()):
            raise InvalidEvidenceError("policy set mismatch")
        for policy in row["policies"].values():
            if not np.isfinite(float(policy.get("error", float("nan")))) or not np.isfinite(float(policy.get("reward", float("nan")))):
                raise InvalidEvidenceError("nonfinite episode policy metric")
            if float(policy.get("validation_signal_scale", 0.0)) <= 1e-10:
                raise InvalidEvidenceError("degenerate episode validation scale")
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
    regime_list = [str(x) for x in regimes]
    if canonical_digest(regime_list) != schedule_row.get("schedule_digest"):
        raise InvalidEvidenceError("regime schedule digest mismatch")
    counts = {r: regime_list.count(r) for r in REGIMES}
    if len(set(counts.values())) != 1:
        raise InvalidEvidenceError("regime programs are not balanced")
    return regime_list


def validate_common(rows: list[dict[str, Any]], phase: str) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[str]]:
    metadata_row, schedule_row, episode_rows, _ = split_evidence_rows(rows)
    expected_programs = program_count(phase)
    if metadata_row.get("protocol_version") != PROTOCOL_VERSION:
        raise InvalidEvidenceError("protocol mismatch")
    if metadata_row.get("preregistration_sha256") != PREREGISTRATION_SHA256:
        raise InvalidEvidenceError("preregistration hash mismatch")
    if metadata_row.get("phase") != phase:
        raise InvalidEvidenceError("phase metadata mismatch")
    if int(metadata_row.get("programs", -1)) != expected_programs:
        raise InvalidEvidenceError("program count metadata mismatch")
    if len(episode_rows) != expected_programs * EPISODES_PER_PROGRAM:
        raise InvalidEvidenceError("episode row count mismatch")
    regimes = validate_episode_structure(episode_rows, expected_programs, schedule_row)
    return metadata_row, schedule_row, episode_rows, regimes


def validate_training_evidence(rows: list[dict[str, Any]]) -> bool:
    validate_common(rows, "training")
    interactions = [r for r in rows if r.get("row_type") == "training_interaction"]
    if len(interactions) != program_count("training") * EPISODES_PER_PROGRAM:
        raise InvalidEvidenceError("training interaction row count mismatch")
    counts: dict[tuple[int, int], int] = {}
    seen = set()
    for row in interactions:
        key = (int(row["program"]), int(row["episode"]))
        if key in seen:
            raise InvalidEvidenceError("duplicate training interaction")
        seen.add(key)
        arm = int(row["semantic_arm"])
        if arm < 0 or arm >= len(POWERS):
            raise InvalidEvidenceError("unknown training arm")
        counts[(int(row["program"]), arm)] = counts.get((int(row["program"]), arm), 0) + 1
        for field in ("reward", "error"):
            if not np.isfinite(float(row[field])):
                raise InvalidEvidenceError("nonfinite training interaction value")
    if set(counts.values()) != {EPISODES_PER_PROGRAM // len(POWERS)}:
        raise InvalidEvidenceError("training arms are not exactly balanced")
    validate_fit_rows(extract_fit_rows(rows))
    return True


def validate_evidence(rows: list[dict[str, Any]], phase: str) -> bool:
    if phase == "training":
        return validate_training_evidence(rows)
    _, _, _, _ = validate_common(rows, phase)
    controller_rows = [r for r in rows if r.get("record_type") == "controller_step"]
    expected_programs = program_count(phase)
    if len(controller_rows) != expected_programs * EPISODES_PER_PROGRAM * len(CONTROLLERS):
        raise InvalidEvidenceError("controller row count mismatch")
    validate_fit_rows(extract_fit_rows(rows))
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
        if row.get("semantic_arm") not in (0, 1, 2, 3):
            raise InvalidEvidenceError("unknown semantic arm")
        if row["controller"] in ("latent_mixture_transfer", "placebo_mixture_transfer"):
            q = row.get("component_weights")
            if not isinstance(q, list) or len(q) != 4 or not np.isfinite(np.asarray(q, dtype=float)).all() or abs(float(np.sum(q)) - 1.0) > 1e-8:
                raise InvalidEvidenceError("invalid mixture component weights")
            qa = row.get("component_weights_after")
            expected = row.get("expected_rewards")
            if not isinstance(qa, list) or len(qa) != 4 or not np.isfinite(np.asarray(qa, dtype=float)).all() or abs(float(np.sum(qa)) - 1.0) > 1e-8:
                raise InvalidEvidenceError("invalid post-observation mixture component weights")
            if not isinstance(expected, list) or len(expected) != 4 or not np.isfinite(np.asarray(expected, dtype=float)).all():
                raise InvalidEvidenceError("invalid mixture expected rewards")
        elif "component_weights" in row:
            raise InvalidEvidenceError("unexpected component weights")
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


def replay_controller_rows(root: str, phase: str, episode_rows: list[dict[str, Any]], expected_controller_rows: list[dict[str, Any]], transfer_params: dict[str, np.ndarray], placebo_params: dict[str, np.ndarray]) -> tuple[bool, int]:
    regenerated = controller_rows_from_episodes(root, phase, episode_rows, transfer_params, placebo_params)
    old = sorted(expected_controller_rows, key=lambda r: (r["program"], r["episode"], r["controller"]))
    new = sorted(regenerated, key=lambda r: (r["program"], r["episode"], r["controller"]))
    mismatches = sum(1 for a, b in zip(old, new) if canonical_json(a) != canonical_json(b))
    mismatches += abs(len(old) - len(new))
    return mismatches == 0, mismatches


def replay_training_interaction_rows(root: str, episode_rows: list[dict[str, Any]], expected: list[dict[str, Any]]) -> tuple[bool, int]:
    regenerated = training_interaction_rows(root, episode_rows)
    old = sorted(expected, key=lambda r: (r["program"], r["episode"]))
    new = sorted(regenerated, key=lambda r: (r["program"], r["episode"]))
    mismatches = sum(1 for a, b in zip(old, new) if canonical_json(a) != canonical_json(b))
    mismatches += abs(len(old) - len(new))
    return mismatches == 0, mismatches


def replay_evidence(root: str, phase: str, path: str, workers: int = 8) -> dict[str, Any]:
    rows = read_evidence(path)
    validate_evidence(rows, phase)
    _, _, episode_rows, _ = split_evidence_rows(rows)
    ep_ok, ep_mismatch = replay_episode_rows(root, phase, episode_rows, workers)
    if phase == "training":
        interactions = [r for r in rows if r.get("row_type") == "training_interaction"]
        int_ok, int_mismatch = replay_training_interaction_rows(root, episode_rows, interactions)
        fit_rows = extract_fit_rows(rows)
        real, placebo = validate_fit_rows(fit_rows)
        refit_real = fit_transfer_parameters(interactions, root, False)
        refit_placebo = fit_transfer_parameters(interactions, root, True)
        real_serial = {"pi": refit_real["pi"].tolist(), "mu": refit_real["mu"].tolist(), "sig": refit_real["sig"].tolist(), "centroids": refit_real["centroids"].tolist()}
        placebo_serial = {"pi": refit_placebo["pi"].tolist(), "mu": refit_placebo["mu"].tolist(), "sig": refit_placebo["sig"].tolist(), "centroids": refit_placebo["centroids"].tolist()}
        real_row = next(r for r in fit_rows if not r.get("placebo"))
        placebo_row = next(r for r in fit_rows if r.get("placebo"))
        fit_ok = canonical_digest(real_serial) == real_row["parameter_sha256"] and canonical_digest(placebo_serial) == placebo_row["parameter_sha256"]
        expected_training_rows = len(interactions)
        expected_training_error = float(np.mean([float(r["error"]) for r in interactions]))
        fit_metadata_ok = all(
            int(row.get("training_rows", -1)) == expected_training_rows
            and float(row.get("training_error_mean", float("nan"))) == expected_training_error
            for row in (real_row, placebo_row)
        )
        exact = ep_ok and int_ok and fit_ok and fit_metadata_ok
        return {
            "replay_type": "mzib5_xpt_training_replay",
            "evidence_path": str(path),
            "phase": phase,
            "episodes_exact": ep_ok,
            "episode_mismatches": ep_mismatch,
            "training_interactions_exact": int_ok,
            "training_interaction_mismatches": int_mismatch,
            "transfer_fit_exact": fit_ok,
            "transfer_fit_metadata_exact": fit_metadata_ok,
            "exact": exact,
        }
    controller_rows = [r for r in rows if r.get("record_type") == "controller_step"]
    fit_rows = extract_fit_rows(rows)
    real, placebo = validate_fit_rows(fit_rows)
    ctrl_ok, ctrl_mismatch = replay_controller_rows(root, phase, episode_rows, controller_rows, real, placebo)
    schedule = regime_schedule(root, phase)
    analysis = analyze(controller_rows, schedule, episode_rows, fit_rows)
    exact = ep_ok and ctrl_ok
    return {
        "replay_type": "mzib5_xpt_replay",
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
    return analyze(controller_rows, schedule, episode_rows, extract_fit_rows(rows))


def require_pinned_openblas() -> None:
    info = openblas_runtime_info()
    if not pinned_openblas_ok(info):
        raise RuntimeError(f"MZIB-5 requires active OpenBLAS Nehalem with one thread and exactly one backend; got {info}")
