from __future__ import annotations

import math
import numpy as np
from scipy.stats import spearmanr, norm


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))
    mae = float(np.mean(np.abs(observed - predicted)))
    rho = float(spearmanr(observed, predicted).statistic) if len(observed) > 1 else math.nan
    return {"RMSE": rmse, "MAE": mae, "Spearman_rho": rho}


def hit_rate(values: np.ndarray, threshold: float = 75.0, inclusive: bool = False) -> float:
    values = np.asarray(values, dtype=float)
    hits = values >= threshold if inclusive else values > threshold
    return float(hits.mean()) if len(values) else math.nan


def top_k_hit_rate(
    ranked_values: np.ndarray,
    k: int,
    threshold: float = 75.0,
    inclusive: bool = False,
) -> float:
    return hit_rate(np.asarray(ranked_values)[:k], threshold=threshold, inclusive=inclusive)


def regression_ece(
    observed: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    levels: np.ndarray | None = None,
) -> float:
    """Expected coverage calibration error for symmetric Gaussian prediction intervals."""
    observed = np.asarray(observed, dtype=float)
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float).clip(min=1e-8)
    if levels is None:
        levels = np.arange(0.1, 1.0, 0.1)
    errors = []
    for level in levels:
        z = norm.ppf((1.0 + level) / 2.0)
        covered = np.abs(observed - mean) <= z * std
        errors.append(abs(float(covered.mean()) - float(level)))
    return float(np.mean(errors))
