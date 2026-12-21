"""MZIB-2 finite-model discrimination benchmark primitives.

Research-only synthetic experiment-selection code. No official validation is
authorized by this module alone and no market or trading claim is made.
"""
from __future__ import annotations

import gzip
import hashlib
import json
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

from marketzero.mzib02 import bytes_digest, canonical_digest, canonical_json

PROTOCOL_VERSION = "MZIB2-FMD-SCIENCE-v1.0"
PREREGISTRATION_SHA256 = "e8f5a4209f48f1b96ea327a21cf48f86e8329df2bb5f147c19817d9cbd6f70d6"
DEVELOPMENT_ROOT = "mzib2-fmd-development-root-v1"
BOOTSTRAP_ANALYSIS_SEED = 2026122201
BOOTSTRAP_DRAWS = 20000
PRACTICAL_MARGIN = 0.005
EVIDENCE_CAP_BYTES = 100 * 1024 * 1024
WALL_CAP_SECONDS = 3 * 60 * 60

MODELS = ("linear", "interaction", "hinge", "sine")
ARMS = ("random_fixed", "geometry_v", "outcome_discrim", "placebo_discrim", "oracle_model")
TAU = 0.8
BUDGET = 48
INITIAL_QUERIES = 4
CANDIDATE_COUNT = 48
VALIDATION_COUNT = 256
REFERENCE_COUNT = 2048
VALIDATION_EPISODES = 768
DEVELOPMENT_EPISODES = 96
VALIDATION_PER_STRATUM = 256
DEVELOPMENT_PER_STRATUM = 32
NOISE_STRATA = (("low", 0.20), ("medium", 0.35), ("high", 0.55))
PHASE_IDS = {"development": 1, "validation": 2}
STREAM_IDS = {
    "model_order": 1,
    "coefficients": 2,
    "initial_design": 3,
    "random_fixed_design": 4,
    "candidate_pool": 5,
    "query_noise": 6,
    "validation_inputs": 7,
    "placebo_permutation": 8,
}


def stream_seed(root: str, phase: str | int, episode: int, stream: str, index: int = 0) -> int:
    phase_id = PHASE_IDS[phase] if isinstance(phase, str) else int(phase)
    material = "|".join(
        [
            "mzib2-fmd-stream-v1",
            str(root),
            str(phase_id),
            str(int(episode)),
            str(STREAM_IDS[stream] if isinstance(stream, str) else int(stream)),
            str(int(index)),
        ]
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def stream_rng(root: str, phase: str | int, episode: int, stream: str, index: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(stream_seed(root, phase, episode, stream, index)))


def stream_commitment(root: str, phase: str, episode: int, stream: str, index: int = 0) -> str:
    material = "|".join(
        [
            "mzib2-fmd-stream-v1",
            str(root),
            str(PHASE_IDS[phase]),
            str(int(episode)),
            str(STREAM_IDS[stream]),
            str(int(index)),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def episodes_per_stratum(phase: str) -> int:
    return VALIDATION_PER_STRATUM if phase == "validation" else DEVELOPMENT_PER_STRATUM


def episode_count(phase: str) -> int:
    return VALIDATION_EPISODES if phase == "validation" else DEVELOPMENT_EPISODES


def stratum_for_episode(phase: str, episode: int) -> tuple[str, float, int]:
    per = episodes_per_stratum(phase)
    idx = int(episode) // per
    local = int(episode) % per
    if idx < 0 or idx >= len(NOISE_STRATA):
        raise ValueError("episode outside strata")
    name, sigma = NOISE_STRATA[idx]
    return name, float(sigma), local


def model_order(root: str, phase: str, stratum_index: int) -> list[str]:
    per = episodes_per_stratum(phase)
    per_model = per // len(MODELS)
    if per_model * len(MODELS) != per:
        raise RuntimeError("stratum size is not divisible by model count")
    base = [m for m in MODELS for _ in range(per_model)]
    rng = stream_rng(root, phase, stratum_index, "model_order", 0)
    order = rng.permutation(len(base))
    return [base[int(i)] for i in order]


def true_model(root: str, phase: str, episode: int) -> str:
    _, _, local = stratum_for_episode(phase, episode)
    stratum_index = int(episode) // episodes_per_stratum(phase)
    return model_order(root, phase, stratum_index)[local]


def phi(model: str, x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    one = arr.ndim == 1
    if one:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 4:
        raise ValueError("inputs must be four-dimensional")
    if model == "linear":
        z = np.column_stack([np.ones(len(arr)), arr[:, 0], arr[:, 1]])
    elif model == "interaction":
        z = np.column_stack([np.ones(len(arr)), arr[:, 0] * arr[:, 1], arr[:, 0] * arr[:, 2]])
    elif model == "hinge":
        z = np.column_stack([np.ones(len(arr)), np.maximum(arr[:, 0], 0.0), np.maximum(arr[:, 1], 0.0)])
    elif model == "sine":
        z = np.column_stack([np.ones(len(arr)), np.sin(np.pi * arr[:, 0]), np.sin(np.pi * arr[:, 1])])
    else:
        raise ValueError(model)
    return z[0] if one else z


def reference_inputs() -> np.ndarray:
    material = "mzib2-fmd-public-reference-v1"
    seed = int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(seed)).uniform(-1.0, 1.0, (REFERENCE_COUNT, 4))


REFERENCE_X = reference_inputs()
GAMMA = {m: (phi(m, REFERENCE_X).T @ phi(m, REFERENCE_X)) / float(len(REFERENCE_X)) for m in MODELS}


def validation_inputs(root: str, phase: str, episode: int) -> np.ndarray:
    return stream_rng(root, phase, episode, "validation_inputs").uniform(-1.0, 1.0, (VALIDATION_COUNT, 4))


class FiniteModelWorld:
    def __init__(self, model: str, coefficients: np.ndarray, noise_scale: float):
        self.model = model
        self.model_index = MODELS.index(model)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.noise_scale = float(noise_scale)

    def signal(self, x: np.ndarray) -> np.ndarray:
        return phi(self.model, x) @ self.coefficients

    def observe(self, x: np.ndarray, noise_draw: float) -> float:
        return float(self.signal(x) + self.noise_scale * float(noise_draw))


def make_world(root: str, phase: str, episode: int) -> tuple[FiniteModelWorld, dict[str, Any]]:
    _, sigma, _ = stratum_for_episode(phase, episode)
    model = true_model(root, phase, episode)
    accepted = None
    draws = 0
    fallback = False
    for draw in range(64):
        draws = draw + 1
        coef = stream_rng(root, phase, episode, "coefficients", draw).normal(0.0, TAU, 3)
        signal = phi(model, REFERENCE_X) @ coef
        scale = float(np.sqrt(np.mean((signal - np.mean(signal)) ** 2)))
        if scale >= 0.05:
            accepted = coef
            break
    if accepted is None:
        accepted = np.array([0.0, 0.8, 0.0])
        fallback = True
    world = FiniteModelWorld(model, accepted, sigma)
    return world, {"coefficient_draws": draws, "coefficient_fallback": fallback, "coefficient_digest": canonical_digest(np.asarray(accepted).tolist())}


def initial_design(root: str, phase: str, episode: int) -> np.ndarray:
    return stream_rng(root, phase, episode, "initial_design").uniform(-1.0, 1.0, (INITIAL_QUERIES, 4))


def random_fixed_design(root: str, phase: str, episode: int) -> np.ndarray:
    return stream_rng(root, phase, episode, "random_fixed_design").uniform(-1.0, 1.0, (BUDGET, 4))


def candidate_pool(root: str, phase: str, episode: int, query_index: int) -> np.ndarray:
    return stream_rng(root, phase, episode, "candidate_pool", query_index).uniform(-1.0, 1.0, (CANDIDATE_COUNT, 4))


def query_noise(root: str, phase: str, episode: int) -> np.ndarray:
    return stream_rng(root, phase, episode, "query_noise").normal(0.0, 1.0, BUDGET)


def placebo_permutation(root: str, phase: str, episode: int, query_index: int, n: int) -> np.ndarray:
    return stream_rng(root, phase, episode, "placebo_permutation", query_index).permutation(n)


class BayesModel:
    def __init__(self, model: str, noise_scale: float):
        self.model = model
        self.noise_scale = float(noise_scale)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BayesModel":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z = phi(self.model, x)
        s2 = self.noise_scale**2
        precision = z.T @ z / s2 + np.eye(z.shape[1]) / (TAU**2)
        cov = np.linalg.inv(precision)
        mean = cov @ (z.T @ y) / s2
        direct = s2 * np.eye(len(x)) + (TAU**2) * (z @ z.T)
        sign, logdet = np.linalg.slogdet(direct)
        if sign <= 0:
            raise FloatingPointError("non-PD marginal covariance")
        sol = np.linalg.solve(direct, y)
        self.mean = mean
        self.cov = cov
        self.logev = float(-0.5 * (len(y) * np.log(2 * np.pi) + logdet + y @ sol))
        return self

    def pred(self, x: np.ndarray) -> np.ndarray:
        return phi(self.model, x) @ self.mean

    def var(self, x: np.ndarray) -> np.ndarray:
        z = phi(self.model, x)
        return np.sum((z @ self.cov) * z, axis=1)


def fit_models(x: np.ndarray, y: np.ndarray, noise_scale: float) -> list[BayesModel]:
    return [BayesModel(m, noise_scale).fit(x, y) for m in MODELS]


def posterior_weights(fits: list[BayesModel]) -> np.ndarray:
    logs = np.asarray([f.logev for f in fits], dtype=float)
    logs = logs - np.max(logs)
    weights = np.exp(logs)
    return weights / np.sum(weights)


def geometry_reductions(fits: list[BayesModel], candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(len(candidates))
    per_model = []
    s2 = fits[0].noise_scale**2
    for fit in fits:
        z = phi(fit.model, candidates)
        zs = z @ fit.cov
        denom = s2 + np.sum(z * zs, axis=1)
        reduction = np.sum((zs @ GAMMA[fit.model]) * zs, axis=1) / denom
        per_model.append(reduction)
        total += reduction / len(fits)
    return total, np.column_stack(per_model)


def posterior_predictive(fits: list[BayesModel], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = posterior_weights(fits)
    preds = np.column_stack([f.pred(x) for f in fits])
    return weights, preds


def choose_candidate(
    arm: str,
    fits: list[BayesModel],
    candidates: np.ndarray,
    true_model_index: int | None,
) -> tuple[int, dict[str, float]]:
    vgeom, per_model = geometry_reductions(fits, candidates)
    if arm == "geometry_v":
        idx = int(np.argmax(vgeom))
    elif arm == "oracle_model":
        if true_model_index is None:
            raise ValueError("oracle requires hidden model index")
        idx = int(np.argmax(per_model[:, true_model_index]))
    elif arm in ("outcome_discrim", "placebo_discrim"):
        weights, preds = posterior_predictive(fits, candidates)
        mean = preds @ weights
        disagreement = np.sum((preds - mean[:, None]) ** 2 * weights, axis=1)
        score = disagreement + 0.15 * vgeom
        idx = int(np.argmax(score))
    else:
        raise ValueError(arm)
    return idx, {
        "geometry_score": float(vgeom[idx]),
        "oracle_score": float(per_model[idx, true_model_index]) if true_model_index is not None else 0.0,
    }


def episode_metrics(world: FiniteModelWorld, x: np.ndarray, y: np.ndarray, xval: np.ndarray) -> dict[str, float | int]:
    fits = fit_models(x, y, world.noise_scale)
    weights, preds = posterior_predictive(fits, xval)
    pred = preds @ weights
    truth = world.signal(xval)
    scale = float(np.sqrt(np.mean((truth - np.mean(truth)) ** 2)))
    error = float(np.sqrt(np.mean((pred - truth) ** 2)) / scale)
    ptrue = float(weights[world.model_index])
    return {
        "error": error,
        "true_posterior": ptrue,
        "posterior_loss": float(1.0 - ptrue),
        "negative_log_posterior": float(-np.log(max(ptrue, 1e-12))),
        "top1_correct": int(int(np.argmax(weights)) == world.model_index),
    }


def run_episode_arm(
    root: str,
    phase: str,
    episode: int,
    arm: str,
    world: FiniteModelWorld,
) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(arm)
    xval = validation_inputs(root, phase, episode)
    init = initial_design(root, phase, episode)
    random_design = random_fixed_design(root, phase, episode)
    noise = query_noise(root, phase, episode)
    xs: list[np.ndarray] = []
    ys: list[float] = []
    steps: list[dict[str, Any]] = []
    for q in range(BUDGET):
        if q < INITIAL_QUERIES:
            x = np.asarray(init[q], dtype=float).copy()
            step = {"query_index": q, "kind": "initial"}
        elif arm == "random_fixed":
            x = np.asarray(random_design[q], dtype=float).copy()
            step = {"query_index": q, "kind": "random_fixed"}
        else:
            cand = candidate_pool(root, phase, episode, q)
            xh = np.asarray(xs, dtype=float)
            yh = np.asarray(ys, dtype=float)
            if arm == "placebo_discrim":
                perm = placebo_permutation(root, phase, episode, q, len(yh))
                ya = yh[perm]
            else:
                ya = yh
            fits = fit_models(xh, ya, world.noise_scale)
            selector_model_index = world.model_index if arm == "oracle_model" else None
            selected, info = choose_candidate(arm, fits, cand, selector_model_index)
            x = np.asarray(cand[selected], dtype=float).copy()
            step = {"query_index": q, "kind": arm, "selected_index": selected, **info}
        y = world.observe(x, noise[q])
        xs.append(x.copy())
        ys.append(float(y))
        step["x"] = [float(v) for v in x]
        step["y"] = float(y)
        steps.append(step)
    xarr = np.asarray(xs, dtype=float)
    yarr = np.asarray(ys, dtype=float)
    return {
        "metrics": episode_metrics(world, xarr, yarr, xval),
        "steps": steps,
        "x_digest": canonical_digest(xarr.tolist()),
        "y_digest": canonical_digest(yarr.tolist()),
    }


def run_episode(task: tuple[str, str, int]) -> dict[str, Any]:
    root, phase, episode = task
    started = time.time()
    stratum, sigma, local = stratum_for_episode(phase, episode)
    world, coef_info = make_world(root, phase, episode)
    arms = {arm: run_episode_arm(root, phase, episode, arm, world) for arm in ARMS}
    commitments = {
        stream: stream_commitment(root, phase, episode, stream)
        for stream in STREAM_IDS
        if stream not in {"coefficients", "candidate_pool", "placebo_permutation"}
    }
    commitments["coefficients_first"] = stream_commitment(root, phase, episode, "coefficients", 0)
    commitments["candidate_pool_first"] = stream_commitment(root, phase, episode, "candidate_pool", INITIAL_QUERIES)
    commitments["placebo_first"] = stream_commitment(root, phase, episode, "placebo_permutation", INITIAL_QUERIES)
    return {
        "row_type": "episode",
        "episode": int(episode),
        "stratum": stratum,
        "noise_scale": sigma,
        "stratum_local_index": local,
        "true_model": world.model,
        **coef_info,
        "stream_commitments": commitments,
        "validation_digest": canonical_digest(validation_inputs(root, phase, episode).tolist()),
        "arms": arms,
        "wall_time_seconds": float(time.time() - started),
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
        "episodes": episode_count(phase),
        "models": list(MODELS),
        "arms": list(ARMS),
        "budget": BUDGET,
        "initial_queries": INITIAL_QUERIES,
        "candidate_count": CANDIDATE_COUNT,
        "validation_count": VALIDATION_COUNT,
        "noise_strata": NOISE_STRATA,
        "tau": TAU,
        "practical_margin": PRACTICAL_MARGIN,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_analysis_seed": BOOTSTRAP_ANALYSIS_SEED,
        "stream_material_template": "mzib2-fmd-stream-v1|{root}|{phase_id}|{episode}|{stream_id}|{index}",
        "stream_ids": STREAM_IDS,
        "phase_ids": PHASE_IDS,
        "module_sha256": bytes_digest(Path(__file__).resolve().read_bytes()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "git_revision": revision,
        "root_commitment_sha256": hashlib.sha256(str(root).encode()).hexdigest(),
    }


def generate_evidence(root: str, phase: str, output: str, workers: int = 8) -> dict[str, Any]:
    if phase not in PHASE_IDS:
        raise ValueError(phase)
    expected = episode_count(phase)
    started = time.time()
    tasks = [(root, phase, e) for e in range(expected)]
    with Pool(int(workers)) as pool:
        episodes = pool.map(run_episode, tasks, chunksize=1)
    episodes.sort(key=lambda r: int(r["episode"]))
    rows = [metadata(root, phase), *episodes]
    out = Path(output)
    if out.exists():
        raise FileExistsError(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpname = tempfile.mkstemp(prefix=out.name + ".", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
                for row in rows:
                    gz.write((canonical_json(row) + "\n").encode())
        os.link(tmpname, out)
        os.unlink(tmpname)
    except Exception:
        try:
            os.unlink(tmpname)
        except FileNotFoundError:
            pass
        raise
    compressed = out.read_bytes()
    elapsed = time.time() - started
    if len(compressed) >= EVIDENCE_CAP_BYTES:
        raise RuntimeError("evidence cap exceeded")
    if elapsed >= WALL_CAP_SECONDS:
        raise RuntimeError("wall cap exceeded")
    return {
        "path": str(out),
        "rows": len(rows),
        "episode_rows": len(episodes),
        "compressed_bytes": len(compressed),
        "compressed_sha256": bytes_digest(compressed),
        "wall_time_seconds": elapsed,
    }


def read_evidence(path: str) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def validate_evidence_rows(rows: list[dict[str, Any]], phase: str) -> None:
    if not rows or rows[0].get("row_type") != "metadata":
        raise ValueError("missing metadata")
    meta = rows[0]
    if meta.get("protocol_version") != PROTOCOL_VERSION or meta.get("preregistration_sha256") != PREREGISTRATION_SHA256:
        raise ValueError("protocol/preregistration mismatch")
    episodes = rows[1:]
    if len(episodes) != episode_count(phase):
        raise ValueError("wrong episode count")
    if sorted(int(r["episode"]) for r in episodes) != list(range(episode_count(phase))):
        raise ValueError("episode ids are not exact")
    for row in episodes:
        if set(row["arms"].keys()) != set(ARMS):
            raise ValueError("arm set mismatch")
        for arm in ARMS:
            if len(row["arms"][arm]["steps"]) != BUDGET:
                raise ValueError("budget mismatch")
    per = episodes_per_stratum(phase)
    for si, (name, _) in enumerate(NOISE_STRATA):
        subset = [row for row in episodes if row["episode"] // per == si]
        if len(subset) != per or any(row["stratum"] != name for row in subset):
            raise ValueError("stratum layout mismatch")
        counts = {m: sum(row["true_model"] == m for row in subset) for m in MODELS}
        if counts != {m: per // len(MODELS) for m in MODELS}:
            raise ValueError("model balance mismatch")


def stratified_bootstrap(differences: dict[str, list[float]], episodes: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(BOOTSTRAP_ANALYSIS_SEED)
    indices_by_stratum = {
        name: np.asarray([i for i, row in enumerate(episodes) if row["stratum"] == name], dtype=int)
        for name, _ in NOISE_STRATA
    }
    observed: dict[str, dict[str, float]] = {}
    for key, vals in differences.items():
        arr = np.asarray(vals, dtype=float)
        boots = np.empty(BOOTSTRAP_DRAWS)
        for b in range(BOOTSTRAP_DRAWS):
            picks = []
            for inds in indices_by_stratum.values():
                picks.append(rng.choice(inds, size=len(inds), replace=True))
            ii = np.concatenate(picks)
            boots[b] = float(np.mean(arr[ii]))
        observed[key] = {
            "mean": float(np.mean(arr)),
            "lower": float(np.quantile(boots, 0.025)),
            "upper": float(np.quantile(boots, 0.975)),
            "median_episode_difference": float(np.median(arr)),
            "positive_episodes": int(np.sum(arr > 0)),
            "episodes": int(len(arr)),
        }
    return observed


def margin_decision(interval: dict[str, float]) -> str:
    if interval["lower"] > PRACTICAL_MARGIN:
        return "PASS"
    if interval["upper"] < PRACTICAL_MARGIN:
        return "FAIL"
    return "INCONCLUSIVE"


def _compare_replay(task: tuple[str, str, dict[str, Any]]) -> tuple[int, bool, str | None]:
    root, phase, row = task
    replayed = run_episode((root, phase, int(row["episode"])))
    old = dict(row)
    new = dict(replayed)
    old.pop("wall_time_seconds", None)
    new.pop("wall_time_seconds", None)
    if canonical_digest(old) == canonical_digest(new):
        return int(row["episode"]), True, None
    return int(row["episode"]), False, canonical_digest(new)


def replay_evidence(root: str, phase: str, path: str, workers: int = 8) -> dict[str, Any]:
    """Regenerate all episodes from the private/public root and compare evidence exactly.

    Wall-time fields are excluded. Floats, query decisions, metrics, digests,
    coefficient-draw metadata and stream commitments must otherwise match exactly.
    """
    rows = read_evidence(path)
    validate_evidence_rows(rows, phase)
    tasks = [(root, phase, row) for row in rows[1:]]
    with Pool(int(workers)) as pool:
        results = pool.map(_compare_replay, tasks, chunksize=1)
    mismatches = [{"episode": e, "replayed_digest": d} for e, ok, d in results if not ok]
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "phase": phase,
        "episodes": len(results),
        "exact": not mismatches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }
    payload["replay_digest"] = canonical_digest(payload)
    return payload


def analyze_evidence(path: str, phase: str = "validation") -> dict[str, Any]:
    rows = read_evidence(path)
    validate_evidence_rows(rows, phase)
    episodes = rows[1:]
    diffs = {
        "mechanism_placebo_minus_outcome": [],
        "practical_geometry_minus_outcome": [],
    }
    secondary = {
        "random_minus_outcome": [],
        "oracle_minus_outcome": [],
        "posterior_loss_placebo_minus_outcome": [],
        "posterior_loss_geometry_minus_outcome": [],
    }
    summaries: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for row in episodes:
        vals = {arm: float(row["arms"][arm]["metrics"]["error"]) for arm in ARMS}
        diffs["mechanism_placebo_minus_outcome"].append(vals["placebo_discrim"] - vals["outcome_discrim"])
        diffs["practical_geometry_minus_outcome"].append(vals["geometry_v"] - vals["outcome_discrim"])
        secondary["random_minus_outcome"].append(vals["random_fixed"] - vals["outcome_discrim"])
        secondary["oracle_minus_outcome"].append(vals["oracle_model"] - vals["outcome_discrim"])
        secondary["posterior_loss_placebo_minus_outcome"].append(
            float(row["arms"]["placebo_discrim"]["metrics"]["posterior_loss"]) - float(row["arms"]["outcome_discrim"]["metrics"]["posterior_loss"])
        )
        secondary["posterior_loss_geometry_minus_outcome"].append(
            float(row["arms"]["geometry_v"]["metrics"]["posterior_loss"]) - float(row["arms"]["outcome_discrim"]["metrics"]["posterior_loss"])
        )
        for arm in ARMS:
            summaries[arm].append(vals[arm])
    intervals = stratified_bootstrap({**diffs, **secondary}, episodes)
    primary = {k: intervals[k] for k in diffs}
    decisions = {k: margin_decision(v) for k, v in primary.items()}
    if all(v == "PASS" for v in decisions.values()):
        overall = "PASS"
    elif decisions["mechanism_placebo_minus_outcome"] == "FAIL":
        overall = "FAIL"
    else:
        overall = "INCONCLUSIVE"
    by_stratum: dict[str, Any] = {}
    for name, _ in NOISE_STRATA:
        subset = [row for row in episodes if row["stratum"] == name]
        by_stratum[name] = {}
        for key in diffs:
            arr = [float(row["arms"]["placebo_discrim" if key.startswith("mechanism") else "geometry_v"]["metrics"]["error"]) - float(row["arms"]["outcome_discrim"]["metrics"]["error"]) for row in subset]
            by_stratum[name][key] = {"mean": float(np.mean(arr)), "median": float(np.median(arr)), "positive_episodes": int(np.sum(np.asarray(arr) > 0)), "episodes": len(arr)}
    return {
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "phase": phase,
        "decision": overall,
        "contrast_decisions": decisions,
        "primary": primary,
        "secondary": {k: intervals[k] for k in secondary},
        "arm_mean_error": {arm: float(np.mean(v)) for arm, v in summaries.items()},
        "by_stratum": by_stratum,
        "episodes": len(episodes),
        "practical_margin": PRACTICAL_MARGIN,
    }
