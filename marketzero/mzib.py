"""MarketZero Intelligence Benchmark primitives.

MZIB measures scientific experiment design in synthetic hidden-law worlds.  It is
research infrastructure only: no result here is a market-alpha or trading claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

INPUT_DIM = 4
DEFAULT_BUDGET = 48
TARGET_NORMALIZED_RMSE = 0.55
CLAIM_CONFIDENCE = 0.60
RIDGE_LAMBDA = 0.05
WORLD_FAMILIES = ("additive_sparse", "interaction_only", "regime_switch", "null")


def basis_names(input_dim: int = INPUT_DIM) -> list[str]:
    names = ["intercept"]
    names.extend(f"x{i}" for i in range(input_dim))
    names.extend(f"x{i}^2" for i in range(input_dim))
    names.extend(f"sin(pi*x{i})" for i in range(input_dim))
    names.extend(f"I[x{i}>0]" for i in range(input_dim))
    names.extend(f"x{i}*x{j}" for i, j in combinations(range(input_dim), 2))
    names.extend(f"I[x{i}>0]*x{j}" for i in range(input_dim) for j in range(input_dim) if i != j)
    return names


def basis_matrix(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    one_dimensional = arr.ndim == 1
    if one_dimensional:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != INPUT_DIM:
        raise ValueError(f"expected input shape (n, {INPUT_DIM})")
    cols = [np.ones(len(arr))]
    cols.extend(arr[:, i] for i in range(INPUT_DIM))
    cols.extend(arr[:, i] ** 2 for i in range(INPUT_DIM))
    cols.extend(np.sin(np.pi * arr[:, i]) for i in range(INPUT_DIM))
    indicators = [(arr[:, i] > 0.0).astype(float) for i in range(INPUT_DIM)]
    cols.extend(indicators)
    cols.extend(arr[:, i] * arr[:, j] for i, j in combinations(range(INPUT_DIM), 2))
    cols.extend(indicators[i] * arr[:, j] for i in range(INPUT_DIM) for j in range(INPUT_DIM) if i != j)
    out = np.column_stack(cols)
    return out[0] if one_dimensional else out


def term_indices(input_dim: int = INPUT_DIM) -> dict[str, list[int]]:
    names = basis_names(input_dim)
    return {
        "linear": [names.index(f"x{i}") for i in range(input_dim)],
        "squared": [names.index(f"x{i}^2") for i in range(input_dim)],
        "sine": [names.index(f"sin(pi*x{i})") for i in range(input_dim)],
        "indicator": [names.index(f"I[x{i}>0]") for i in range(input_dim)],
        "pairwise": [names.index(f"x{i}*x{j}") for i, j in combinations(range(input_dim), 2)],
        "regime_pairwise": [names.index(f"I[x{i}>0]*x{j}") for i in range(input_dim) for j in range(input_dim) if i != j],
    }


@dataclass(frozen=True)
class HiddenLawWorld:
    family: str
    seed: int
    noise_scale: float
    coefficients: np.ndarray
    input_dim: int = INPUT_DIM

    def signal(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(basis_matrix(x), dtype=float) @ self.coefficients

    def observe(self, x: np.ndarray, noise_draw: float) -> float:
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.input_dim,):
            raise ValueError(f"expected one input vector of shape ({self.input_dim},)")
        if np.any(np.abs(arr) > 1.0 + 1e-12):
            raise ValueError("query outside preregistered input bounds")
        return float(self.signal(arr) + self.noise_scale * float(noise_draw))


def make_world(family: str, seed: int) -> HiddenLawWorld:
    if family not in WORLD_FAMILIES:
        raise ValueError(f"unknown world family: {family}")
    rng = np.random.default_rng(seed)
    coefficients = np.zeros(len(basis_names()), dtype=float)
    coefficients[0] = float(rng.uniform(-0.15, 0.15))
    idx = term_indices()

    def random_coefficients(count: int, low: float = 0.65, high: float = 1.25) -> np.ndarray:
        return rng.uniform(low, high, count) * rng.choice([-1.0, 1.0], count)

    if family == "additive_sparse":
        pool = np.asarray(idx["linear"] + idx["squared"] + idx["sine"] + idx["pairwise"], dtype=int)
        chosen = rng.choice(pool, size=5, replace=False)
        coefficients[chosen] = random_coefficients(5)
    elif family == "interaction_only":
        pool = np.asarray(idx["pairwise"], dtype=int)
        chosen = rng.choice(pool, size=4, replace=False)
        coefficients[chosen] = random_coefficients(4, 0.85, 1.45)
    elif family == "regime_switch":
        names = basis_names()
        x1 = names.index("x1")
        regime = names.index("I[x0>0]*x1")
        magnitude = float(rng.uniform(0.85, 1.25))
        sign = float(rng.choice([-1.0, 1.0]))
        coefficients[x1] = -sign * magnitude
        coefficients[regime] = 2.0 * sign * magnitude
        pool = np.asarray(idx["squared"] + idx["sine"] + idx["pairwise"], dtype=int)
        chosen = rng.choice(pool, size=2, replace=False)
        coefficients[chosen] += random_coefficients(2, 0.45, 0.8)
    noise_scale = float(rng.uniform(0.06, 0.11)) if family != "null" else float(rng.uniform(0.35, 0.55))
    return HiddenLawWorld(family=family, seed=int(seed), noise_scale=noise_scale, coefficients=coefficients)


@dataclass
class RidgeModel:
    coefficients: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(basis_matrix(x), dtype=float) @ self.coefficients


def fit_ridge(x: np.ndarray, y: np.ndarray, ridge_lambda: float = RIDGE_LAMBDA) -> RidgeModel:
    phi = np.asarray(basis_matrix(x), dtype=float)
    target = np.asarray(y, dtype=float).reshape(-1)
    if phi.shape[0] != target.shape[0]:
        raise ValueError("x/y row mismatch")
    penalty = np.eye(phi.shape[1]) * float(ridge_lambda)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(phi.T @ phi + penalty, phi.T @ target)
    return RidgeModel(coefficients=coefficients)


def rmse(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return float(np.sqrt(np.mean(arr * arr)))


def normalized_rmse(model: RidgeModel, x: np.ndarray, y: np.ndarray) -> float:
    target = np.asarray(y, dtype=float).reshape(-1)
    if len(target) < 2:
        raise ValueError("normalized RMSE requires at least two validation rows")
    mean_baseline = rmse(target - np.mean(target))
    if mean_baseline <= 0.0:
        raise ValueError("normalized RMSE is undefined when validation outcomes are constant")
    return rmse(model.predict(x) - target) / mean_baseline


def cross_validated_confidence(x: np.ndarray, y: np.ndarray, folds: int = 4) -> float:
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float).reshape(-1)
    n = len(arr_y)
    if n < int(folds) * 2:
        return 0.0
    order = np.arange(n)
    predictions = np.zeros(n)
    for fold in range(int(folds)):
        test = order[fold::int(folds)]
        train = np.setdiff1d(order, test)
        model = fit_ridge(arr_x[train], arr_y[train])
        predictions[test] = model.predict(arr_x[test])
    residual = rmse(arr_y - predictions)
    baseline = rmse(arr_y - np.mean(arr_y))
    if baseline <= 0.0:
        return 0.0
    return float(np.clip(1.0 - residual / baseline, 0.0, 1.0))


@dataclass
class Hypothesis:
    model: RidgeModel
    confidence: float
    claimed_law: bool


class BaseAgent:
    name = "base"

    def __init__(self, seed: int, input_dim: int = INPUT_DIM):
        self.rng = np.random.default_rng(seed)
        self.input_dim = int(input_dim)

    def choose(self, x_history: np.ndarray, y_history: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def finalize(self, x_history: np.ndarray, y_history: np.ndarray) -> Hypothesis:
        model = fit_ridge(x_history, y_history)
        confidence = cross_validated_confidence(x_history, y_history)
        return Hypothesis(model=model, confidence=confidence, claimed_law=confidence >= CLAIM_CONFIDENCE)


class RandomUniformAgent(BaseAgent):
    name = "random_uniform"

    def choose(self, x_history: np.ndarray, y_history: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, self.input_dim)


class FixedDiversityAgent(BaseAgent):
    name = "fixed_diversity"

    def __init__(self, seed: int, input_dim: int = INPUT_DIM, budget: int = DEFAULT_BUDGET, pool_size: int = 2048):
        super().__init__(seed, input_dim)
        pool_rng = np.random.default_rng(seed + 77_000)
        pool = pool_rng.uniform(-1.0, 1.0, (int(pool_size), self.input_dim))
        selected_indices = [int(pool_rng.integers(len(pool)))]
        for _ in range(int(budget) - 1):
            selected_points = pool[np.asarray(selected_indices, dtype=int)]
            distances = np.min(np.linalg.norm(pool[:, None, :] - selected_points[None, :, :], axis=2), axis=1)
            distances[np.asarray(selected_indices, dtype=int)] = -1.0
            selected_indices.append(int(np.argmax(distances)))
        self.sequence = pool[np.asarray(selected_indices, dtype=int)][: int(budget)]

    def choose(self, x_history: np.ndarray, y_history: np.ndarray) -> np.ndarray:
        index = len(x_history)
        if index >= len(self.sequence):
            raise RuntimeError("fixed diversity sequence exhausted")
        return np.asarray(self.sequence[index], dtype=float)


class ActiveEvidenceAgent(BaseAgent):
    name = "active_evidence"

    def __init__(self, seed: int, input_dim: int = INPUT_DIM, initial_random: int = 8, candidate_count: int = 256, committee_size: int = 5):
        super().__init__(seed, input_dim)
        self.initial_random = int(initial_random)
        self.candidate_count = int(candidate_count)
        self.committee_size = int(committee_size)

    @staticmethod
    def _zscore(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        scale = float(np.std(arr))
        if scale <= 1e-12:
            return np.zeros_like(arr)
        return (arr - float(np.mean(arr))) / scale

    def choose(self, x_history: np.ndarray, y_history: np.ndarray) -> np.ndarray:
        if len(x_history) < self.initial_random:
            return self.rng.uniform(-1.0, 1.0, self.input_dim)
        candidates = self.rng.uniform(-1.0, 1.0, (self.candidate_count, self.input_dim))
        phi_hist = np.asarray(basis_matrix(x_history), dtype=float)
        penalty = np.eye(phi_hist.shape[1]) * RIDGE_LAMBDA
        penalty[0, 0] = 0.0
        precision = phi_hist.T @ phi_hist + penalty
        inverse = np.linalg.inv(precision)
        phi_candidates = np.asarray(basis_matrix(candidates), dtype=float)
        posterior_variance = np.sum((phi_candidates @ inverse) * phi_candidates, axis=1)

        n = len(y_history)
        committee_predictions = []
        for _ in range(self.committee_size):
            sample = self.rng.integers(0, n, n)
            model = fit_ridge(np.asarray(x_history)[sample], np.asarray(y_history)[sample])
            committee_predictions.append(model.predict(candidates))
        committee_variance = np.var(np.asarray(committee_predictions), axis=0)
        score = self._zscore(posterior_variance) + self._zscore(committee_variance)
        return np.asarray(candidates[int(np.argmax(score))], dtype=float)


class HybridDiversityActiveAgent(ActiveEvidenceAgent):
    name = "hybrid_diversity_active"

    def __init__(self, seed: int, input_dim: int = INPUT_DIM, budget: int = DEFAULT_BUDGET, coverage_queries: int = 12, candidate_count: int = 256, committee_size: int = 5):
        super().__init__(seed, input_dim, initial_random=coverage_queries, candidate_count=candidate_count, committee_size=committee_size)
        self.coverage_queries = int(coverage_queries)
        self.diversity_sequence = FixedDiversityAgent(seed, input_dim, budget=budget).sequence

    def choose(self, x_history: np.ndarray, y_history: np.ndarray) -> np.ndarray:
        if len(x_history) < self.coverage_queries:
            return np.asarray(self.diversity_sequence[len(x_history)], dtype=float)
        return super().choose(x_history, y_history)


def agent_by_name(name: str, seed: int, budget: int = DEFAULT_BUDGET) -> BaseAgent:
    if name == RandomUniformAgent.name:
        return RandomUniformAgent(seed)
    if name == FixedDiversityAgent.name:
        return FixedDiversityAgent(seed, budget=budget)
    if name == ActiveEvidenceAgent.name:
        return ActiveEvidenceAgent(seed)
    if name == HybridDiversityActiveAgent.name:
        return HybridDiversityActiveAgent(seed, budget=budget)
    raise ValueError(f"unknown agent: {name}")


def generate_validation(world: HiddenLawWorld, count: int = 512) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(world.seed + 991_000)
    x = rng.uniform(-1.0, 1.0, (int(count), world.input_dim))
    noise = rng.normal(0.0, 1.0, int(count))
    y = np.asarray([world.observe(row, noise_draw) for row, noise_draw in zip(x, noise)], dtype=float)
    return x, y


def run_episode(family: str, agent_name: str, seed: int, budget: int = DEFAULT_BUDGET, validation_count: int = 512) -> dict:
    world = make_world(family, seed)
    agent = agent_by_name(agent_name, seed + 13_000, budget=budget)
    noise_rng = np.random.default_rng(seed + 17_000)
    x_rows = []
    y_rows = []
    for _ in range(int(budget)):
        x_history = np.asarray(x_rows, dtype=float).reshape(-1, INPUT_DIM) if x_rows else np.empty((0, INPUT_DIM))
        y_history = np.asarray(y_rows, dtype=float)
        query = agent.choose(x_history, y_history)
        outcome = world.observe(query, noise_rng.normal())
        x_rows.append(np.asarray(query, dtype=float).copy())
        y_rows.append(float(outcome))
    x_train = np.asarray(x_rows, dtype=float)
    y_train = np.asarray(y_rows, dtype=float)
    hypothesis = agent.finalize(x_train, y_train)
    x_validation, y_validation = generate_validation(world, validation_count)
    post_lock_nrmse = normalized_rmse(hypothesis.model, x_validation, y_validation)

    audit = []
    first_target = int(budget) + 1
    minimum_fit_rows = 6
    for count in range(minimum_fit_rows, int(budget) + 1):
        prefix_model = fit_ridge(x_train[:count], y_train[:count])
        score = normalized_rmse(prefix_model, x_validation, y_validation)
        audit.append({"query_count": count, "normalized_rmse": score, "prediction_score": float(1.0 - score)})
        if first_target == int(budget) + 1 and score <= TARGET_NORMALIZED_RMSE:
            first_target = count

    return {
        "family": family,
        "agent": agent_name,
        "seed": int(seed),
        "budget": int(budget),
        "post_lock_normalized_rmse": post_lock_nrmse,
        "post_lock_prediction_score": float(1.0 - post_lock_nrmse),
        "queries_to_target": first_target,
        "confidence": float(hypothesis.confidence),
        "claimed_law": bool(hypothesis.claimed_law),
        "noise_scale": float(world.noise_scale),
        "audit_curve": audit,
    }


def paired_agent_comparison(rows: list[dict], numerator_agent: str, baseline_agent: str) -> dict:
    numerator_rows = {(row["family"], row["seed"]): row for row in rows if row["agent"] == numerator_agent and row["family"] != "null"}
    baseline_rows = {(row["family"], row["seed"]): row for row in rows if row["agent"] == baseline_agent and row["family"] != "null"}
    shared = sorted(set(numerator_rows) & set(baseline_rows))
    wins = [numerator_rows[key]["post_lock_normalized_rmse"] < baseline_rows[key]["post_lock_normalized_rmse"] for key in shared]
    return {
        "pairs": len(shared),
        "active_win_rate": float(np.mean(wins)) if wins else None,
        "mean_active_minus_baseline_nrmse": float(np.mean([numerator_rows[key]["post_lock_normalized_rmse"] - baseline_rows[key]["post_lock_normalized_rmse"] for key in shared])) if shared else None,
    }


def summarize_rows(rows: list[dict]) -> dict:
    families = sorted({row["family"] for row in rows})
    agents = sorted({row["agent"] for row in rows})
    summary = {"families": {}, "agents": {}, "paired": {}}
    for family in families:
        family_rows = [row for row in rows if row["family"] == family]
        summary["families"][family] = {
            "runs": len(family_rows),
            "mean_post_lock_normalized_rmse": float(np.mean([row["post_lock_normalized_rmse"] for row in family_rows])),
            "false_claim_rate": float(np.mean([row["claimed_law"] for row in family_rows])),
        }
    for agent in agents:
        agent_rows = [row for row in rows if row["agent"] == agent]
        non_null = [row for row in agent_rows if row["family"] != "null"]
        null = [row for row in agent_rows if row["family"] == "null"]
        summary["agents"][agent] = {
            "runs": len(agent_rows),
            "non_null_mean_post_lock_normalized_rmse": float(np.mean([row["post_lock_normalized_rmse"] for row in non_null])),
            "non_null_mean_post_lock_prediction_score": float(np.mean([row.get("post_lock_prediction_score", 1.0 - row["post_lock_normalized_rmse"]) for row in non_null])),
            "non_null_median_queries_to_target": float(np.median([row["queries_to_target"] for row in non_null])),
            "null_false_claim_rate": float(np.mean([row["claimed_law"] for row in null])),
            "mean_confidence_null": float(np.mean([row["confidence"] for row in null])),
            "mean_confidence_non_null": float(np.mean([row["confidence"] for row in non_null])),
        }
    active_rows = {(row["family"], row["seed"]): row for row in rows if row["agent"] == ActiveEvidenceAgent.name and row["family"] != "null"}
    for baseline in (RandomUniformAgent.name, FixedDiversityAgent.name):
        baseline_rows = {(row["family"], row["seed"]): row for row in rows if row["agent"] == baseline and row["family"] != "null"}
        shared = sorted(set(active_rows) & set(baseline_rows))
        wins = [active_rows[key]["post_lock_normalized_rmse"] < baseline_rows[key]["post_lock_normalized_rmse"] for key in shared]
        summary["paired"][f"active_vs_{baseline}"] = {
            "pairs": len(shared),
            "active_win_rate": float(np.mean(wins)) if wins else None,
            "mean_active_minus_baseline_nrmse": float(np.mean([active_rows[key]["post_lock_normalized_rmse"] - baseline_rows[key]["post_lock_normalized_rmse"] for key in shared])) if shared else None,
        }
    unique_seed_count = len({int(row["seed"]) for row in rows})
    summary["unique_seed_count"] = unique_seed_count
    active = summary["agents"].get(ActiveEvidenceAgent.name, {})
    random_stats = summary["agents"].get(RandomUniformAgent.name, {})
    diversity = summary["agents"].get(FixedDiversityAgent.name, {})
    summary["acceptance"] = {
        "at_least_24_unique_seeds": bool(unique_seed_count >= 24),
        "active_beats_random_mean_nrmse": bool(active.get("non_null_mean_post_lock_normalized_rmse", 1e9) < random_stats.get("non_null_mean_post_lock_normalized_rmse", -1e9)),
        "active_beats_diversity_mean_nrmse": bool(active.get("non_null_mean_post_lock_normalized_rmse", 1e9) < diversity.get("non_null_mean_post_lock_normalized_rmse", -1e9)),
        "active_median_queries_not_worse_than_random_by_one": bool(active.get("non_null_median_queries_to_target", 1e9) <= random_stats.get("non_null_median_queries_to_target", -1e9) + 1.0),
        "active_median_queries_not_worse_than_diversity_by_one": bool(active.get("non_null_median_queries_to_target", 1e9) <= diversity.get("non_null_median_queries_to_target", -1e9) + 1.0),
        "active_null_false_claim_within_10pp_of_random": bool(active.get("null_false_claim_rate", 1e9) <= random_stats.get("null_false_claim_rate", -1e9) + 0.10),
        "active_null_false_claim_within_10pp_of_diversity": bool(active.get("null_false_claim_rate", 1e9) <= diversity.get("null_false_claim_rate", -1e9) + 0.10),
    }
    summary["acceptance"]["all_pass"] = bool(all(summary["acceptance"].values()))
    return summary


def summarize_hybrid_rows(rows: list[dict]) -> dict:
    summary = summarize_rows(rows)
    hybrid = summary["agents"].get(HybridDiversityActiveAgent.name, {})
    active = summary["agents"].get(ActiveEvidenceAgent.name, {})
    diversity = summary["agents"].get(FixedDiversityAgent.name, {})
    summary["paired"] = {
        "hybrid_vs_fixed_diversity": paired_agent_comparison(rows, HybridDiversityActiveAgent.name, FixedDiversityAgent.name),
        "hybrid_vs_active_evidence": paired_agent_comparison(rows, HybridDiversityActiveAgent.name, ActiveEvidenceAgent.name),
        "active_vs_fixed_diversity_replication": paired_agent_comparison(rows, ActiveEvidenceAgent.name, FixedDiversityAgent.name),
    }
    summary["acceptance"] = {
        "at_least_24_unique_seeds": bool(summary.get("unique_seed_count", 0) >= 24),
        "hybrid_beats_diversity_mean_nrmse": bool(hybrid.get("non_null_mean_post_lock_normalized_rmse", 1e9) < diversity.get("non_null_mean_post_lock_normalized_rmse", -1e9)),
        "hybrid_median_queries_not_worse_than_diversity": bool(hybrid.get("non_null_median_queries_to_target", 1e9) <= diversity.get("non_null_median_queries_to_target", -1e9)),
        "hybrid_beats_active_mean_nrmse": bool(hybrid.get("non_null_mean_post_lock_normalized_rmse", 1e9) < active.get("non_null_mean_post_lock_normalized_rmse", -1e9)),
        "hybrid_median_queries_not_worse_than_active": bool(hybrid.get("non_null_median_queries_to_target", 1e9) <= active.get("non_null_median_queries_to_target", -1e9)),
        "hybrid_null_false_claim_within_10pp_of_active": bool(hybrid.get("null_false_claim_rate", 1e9) <= active.get("null_false_claim_rate", -1e9) + 0.10),
        "hybrid_null_false_claim_within_10pp_of_diversity": bool(hybrid.get("null_false_claim_rate", 1e9) <= diversity.get("null_false_claim_rate", -1e9) + 0.10),
    }
    summary["acceptance"]["all_pass"] = bool(all(summary["acceptance"].values()))
    return summary


def run_benchmark(
    seeds: list[int] | range,
    budget: int = DEFAULT_BUDGET,
    validation_count: int = 512,
    agents: tuple[str, ...] = (RandomUniformAgent.name, FixedDiversityAgent.name, ActiveEvidenceAgent.name),
    summary_mode: str = "mzib0",
) -> tuple[list[dict], dict]:
    rows = []
    for seed in seeds:
        for family in WORLD_FAMILIES:
            for agent in agents:
                rows.append(run_episode(family, agent, int(seed), budget=budget, validation_count=validation_count))
    if summary_mode == "hybrid":
        return rows, summarize_hybrid_rows(rows)
    if summary_mode != "mzib0":
        raise ValueError(f"unknown summary mode: {summary_mode}")
    return rows, summarize_rows(rows)
