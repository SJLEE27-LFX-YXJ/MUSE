from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

from .config import MUSEConfig
from .descriptors import physicochemical_guidance, structural_proximity_weights
from .ensemble import EnsemblePrediction, CalibrationResult
from .features import diversity_features


@dataclass
class AcquisitionResult:
    ranking: pd.DataFrame
    selected: pd.DataFrame


def minmax(values: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values.copy()
    lower = float(np.nanmin(values))
    upper = float(np.nanmax(values))
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("Acquisition component contains non-finite values.")
    return (values - lower) / (upper - lower + epsilon)


def _min_distance_to_refs(base: np.ndarray, refs: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    if refs.size == 0:
        return np.ones(len(base), dtype=float)
    result = np.empty(len(base), dtype=float)
    for start in range(0, len(base), chunk_size):
        stop = min(start + chunk_size, len(base))
        result[start:stop] = cdist(base[start:stop], refs, metric="euclidean").min(axis=1)
    return result


def _kernel_scale(base: np.ndarray) -> float:
    if len(base) <= 1:
        return 1.0
    count = min(256, len(base))
    idx = np.linspace(0, len(base) - 1, num=count, dtype=int)
    distances = pdist(base[idx], metric="euclidean")
    positive = distances[distances > 0]
    return float(np.median(positive)) if len(positive) else 1.0


def _diversity_components(
    candidate_features: np.ndarray,
    history_features: np.ndarray,
    selected_features: np.ndarray,
    kernel_scale: float,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    refs = history_features
    if len(selected_features):
        refs = np.concatenate([history_features, selected_features], axis=0)
    novelty_raw = _min_distance_to_refs(candidate_features, refs)
    diversity = minmax(novelty_raw, epsilon)

    history_dist = _min_distance_to_refs(candidate_features, history_features)
    history_gain = 1.0 - np.exp(-np.square(history_dist) / (kernel_scale**2 + epsilon))
    if len(selected_features):
        selected_dist = _min_distance_to_refs(candidate_features, selected_features)
        selected_gain = 1.0 - np.exp(-np.square(selected_dist) / (kernel_scale**2 + epsilon))
        redundancy_raw = np.exp(-selected_dist)
    else:
        selected_gain = np.ones(len(candidate_features), dtype=float)
        redundancy_raw = np.zeros(len(candidate_features), dtype=float)
    submodular_gain = minmax(np.clip(history_gain * selected_gain, 0.0, None), epsilon)
    redundancy = minmax(redundancy_raw, epsilon)
    return diversity, redundancy, submodular_gain


def _build_common_frame(
    candidates: pd.DataFrame,
    prediction: EnsemblePrediction,
    calibration: CalibrationResult,
    config: MUSEConfig,
) -> pd.DataFrame:
    vcol = config.data.variant_column
    variants = candidates[vcol].astype(str).tolist()
    if len(variants) != len(prediction.mean):
        raise ValueError("Candidate and prediction counts do not match.")

    proximity_weights = structural_proximity_weights(config)
    phi_breakdowns = [
        physicochemical_guidance(variant, config, proximity_weights=proximity_weights)
        for variant in variants
    ]
    phi_raw = np.asarray([item.phi_raw for item in phi_breakdowns], dtype=float)
    calibrated_std = np.asarray(prediction.raw_std, dtype=float) * calibration.factor

    result = candidates.copy()
    result["Predicted_objective"] = np.asarray(prediction.mean, dtype=float)
    if config.data.objective_column.lower() == "ee":
        result["Predicted_ee"] = np.asarray(prediction.mean, dtype=float)
    result["Raw_uncertainty"] = np.asarray(prediction.raw_std, dtype=float)
    result["Calibration_factor"] = calibration.factor
    result["Calibrated_uncertainty"] = calibrated_std
    result["Mean_norm"] = minmax(prediction.mean, config.acquisition.epsilon)
    result["Uncertainty_norm"] = minmax(calibrated_std, config.acquisition.epsilon)
    result["Phi_raw"] = phi_raw
    result["Phi_norm"] = minmax(phi_raw, config.acquisition.epsilon)
    result["Mutation_count"] = [
        sum(a != b for a, b in zip(v, config.wild_type)) for v in variants
    ]
    result["Mutated_sites"] = [
        ";".join(
            str(config.positions[i])
            for i, (a, b) in enumerate(zip(config.wild_type, v))
            if a != b
        )
        or "WT"
        for v in variants
    ]
    for site_idx, position in enumerate(config.positions):
        result[f"Phi_site_{position}"] = [
            item.site_scores[site_idx] for item in phi_breakdowns
        ]
        result[f"Proximity_weight_{position}"] = [
            item.proximity_weights[site_idx] for item in phi_breakdowns
        ]
    return result


def _thompson_score(prediction: EnsemblePrediction, config: MUSEConfig) -> np.ndarray:
    rng = np.random.default_rng(config.acquisition.thompson_seed)
    members = np.asarray(prediction.member_predictions, dtype=float)
    if members.ndim == 2 and members.shape[0] > 1:
        return members[int(rng.integers(0, members.shape[0]))]
    return rng.normal(
        loc=np.asarray(prediction.mean, dtype=float),
        scale=np.maximum(np.asarray(prediction.raw_std, dtype=float), 1e-12),
    )


def _initial_score(
    frame: pd.DataFrame,
    prediction: EnsemblePrediction,
    strategy: str,
    diversity: np.ndarray,
    redundancy: np.ndarray,
    submodular: np.ndarray,
    config: MUSEConfig,
) -> np.ndarray:
    acq = config.acquisition
    mean = frame["Predicted_objective"].to_numpy(dtype=float)
    calibrated = frame["Calibrated_uncertainty"].to_numpy(dtype=float)
    mean_norm = frame["Mean_norm"].to_numpy(dtype=float)
    uncertainty_norm = frame["Uncertainty_norm"].to_numpy(dtype=float)
    phi_norm = frame["Phi_norm"].to_numpy(dtype=float)

    if strategy == "MUSE":
        return (
            acq.alpha_mean * mean_norm
            + acq.beta_uncertainty * uncertainty_norm
            + acq.gamma_phi * phi_norm
        )
    if strategy == "GREEDY":
        return mean
    if strategy == "UCB":
        return mean + math.sqrt(max(acq.xi, 0.0)) * calibrated
    if strategy == "DIVERSITY_UCB":
        return (
            mean_norm
            + math.sqrt(max(acq.xi, 0.0)) * uncertainty_norm
            + acq.diversity_lambda * diversity
        )
    if strategy == "CALIBRATED_QD":
        return (
            mean_norm
            + math.sqrt(max(acq.xi, 0.0)) * uncertainty_norm
            + 0.5 * acq.diversity_lambda * diversity
            + acq.diversity_lambda * submodular
            - acq.redundancy_lambda * redundancy
            + acq.qd_phi_weight * phi_norm
        )
    if strategy == "THOMPSON_SAMPLING":
        return _thompson_score(prediction, config)
    if strategy == "RANDOM":
        rng = np.random.default_rng(acq.random_seed)
        return rng.random(len(frame))
    raise ValueError(f"Unsupported acquisition strategy {strategy!r}")


def _sequential_select(
    frame: pd.DataFrame,
    candidate_features: np.ndarray,
    history_features: np.ndarray,
    strategy: str,
    top_n: int,
    config: MUSEConfig,
) -> pd.DataFrame:
    acq = config.acquisition
    available = np.ones(len(frame), dtype=bool)
    selected_indices: list[int] = []
    records: list[dict[str, float | int]] = []
    scale = _kernel_scale(candidate_features)
    mean_norm = frame["Mean_norm"].to_numpy(dtype=float)
    uncertainty_norm = frame["Uncertainty_norm"].to_numpy(dtype=float)
    phi_norm = frame["Phi_norm"].to_numpy(dtype=float)

    for selection_rank in range(1, min(top_n, len(frame)) + 1):
        selected_features = (
            candidate_features[np.asarray(selected_indices, dtype=int)]
            if selected_indices
            else np.empty((0, candidate_features.shape[1]), dtype=float)
        )
        diversity, redundancy, submodular = _diversity_components(
            candidate_features,
            history_features,
            selected_features,
            scale,
            acq.epsilon,
        )
        if strategy == "DIVERSITY_UCB":
            score = (
                mean_norm
                + math.sqrt(max(acq.xi, 0.0)) * uncertainty_norm
                + acq.diversity_lambda * diversity
            )
        else:
            score = (
                mean_norm
                + math.sqrt(max(acq.xi, 0.0)) * uncertainty_norm
                + 0.5 * acq.diversity_lambda * diversity
                + acq.diversity_lambda * submodular
                - acq.redundancy_lambda * redundancy
                + acq.qd_phi_weight * phi_norm
            )
        score = np.where(available, score, -np.inf)
        index = int(np.argmax(score))
        if not np.isfinite(score[index]):
            break
        selected_indices.append(index)
        available[index] = False
        records.append(
            {
                "_index": index,
                "Selection_rank": selection_rank,
                "Acquisition_score": float(score[index]),
                "Selection_diversity": float(diversity[index]),
                "Selection_redundancy": float(redundancy[index]),
                "Selection_submodular_gain": float(submodular[index]),
            }
        )

    selected = frame.iloc[[int(x["_index"]) for x in records]].copy().reset_index(drop=True)
    selected.insert(0, "Selection_rank", [int(x["Selection_rank"]) for x in records])
    selected["Acquisition_score"] = [float(x["Acquisition_score"]) for x in records]
    selected["Selection_diversity"] = [float(x["Selection_diversity"]) for x in records]
    selected["Selection_redundancy"] = [float(x["Selection_redundancy"]) for x in records]
    selected["Selection_submodular_gain"] = [
        float(x["Selection_submodular_gain"]) for x in records
    ]
    return selected


def rank_and_select_candidates(
    candidates: pd.DataFrame,
    training_variants: list[str],
    prediction: EnsemblePrediction,
    calibration: CalibrationResult,
    config: MUSEConfig,
    top_n: int,
) -> AcquisitionResult:
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    strategy = config.acquisition.strategy.upper()
    frame = _build_common_frame(candidates, prediction, calibration, config)
    vcol = config.data.variant_column
    candidate_variants = frame[vcol].astype(str).tolist()
    candidate_repr = diversity_features(candidate_variants, config)
    history_repr = diversity_features(training_variants, config)
    scale = _kernel_scale(candidate_repr)
    diversity, redundancy, submodular = _diversity_components(
        candidate_repr,
        history_repr,
        np.empty((0, candidate_repr.shape[1]), dtype=float),
        scale,
        config.acquisition.epsilon,
    )
    frame["Initial_diversity"] = diversity
    frame["Initial_redundancy"] = redundancy
    frame["Initial_submodular_gain"] = submodular
    initial_score = _initial_score(
        frame, prediction, strategy, diversity, redundancy, submodular, config
    )
    frame["Acquisition_strategy"] = strategy
    frame["Initial_acquisition_score"] = initial_score

    ranking = frame.sort_values(
        ["Initial_acquisition_score", "Predicted_objective", "Calibrated_uncertainty", vcol],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking.insert(0, "Rank", np.arange(1, len(ranking) + 1))

    if strategy in {"CALIBRATED_QD", "DIVERSITY_UCB"}:
        selected = _sequential_select(
            frame,
            candidate_repr,
            history_repr,
            strategy,
            top_n,
            config,
        )
    else:
        selected = ranking.head(min(top_n, len(ranking))).copy()
        selected.insert(0, "Selection_rank", np.arange(1, len(selected) + 1))
        selected["Acquisition_score"] = selected["Initial_acquisition_score"]
        selected["Selection_diversity"] = selected["Initial_diversity"]
        selected["Selection_redundancy"] = selected["Initial_redundancy"]
        selected["Selection_submodular_gain"] = selected["Initial_submodular_gain"]
    return AcquisitionResult(ranking=ranking, selected=selected)
