import numpy as np
import pandas as pd

from muse.acquisition import rank_and_select_candidates
from muse.config import load_config
from muse.ensemble import EnsemblePrediction, CalibrationResult


def _prediction():
    return EnsemblePrediction(
        mean=np.array([90.0, 70.0, 10.0]),
        raw_std=np.array([2.0, 5.0, 1.0]),
        member_predictions=np.array(
            [[89.0, 68.0, 11.0], [91.0, 72.0, 9.0]], dtype=float
        ),
    )


def _calibration():
    return CalibrationResult(
        factor=2.0,
        oob_rmse=1.0,
        mean_oob_raw_std=0.5,
        valid_oob_samples=3,
        fallback_used=False,
    )


def test_muse_score_is_fixed_weighted_sum():
    config = load_config("configs/demo_quick.yaml")
    candidates = pd.DataFrame({"Variant": ["RACS", "MEWY", "SELY"]})
    result = rank_and_select_candidates(
        candidates=candidates,
        training_variants=["RELY", "MELY"],
        prediction=_prediction(),
        calibration=_calibration(),
        config=config,
        top_n=2,
    )
    ranked = result.ranking
    expected = (
        0.50 * ranked["Mean_norm"]
        + 0.30 * ranked["Uncertainty_norm"]
        + 0.20 * ranked["Phi_norm"]
    )
    assert np.allclose(ranked["Initial_acquisition_score"], expected)


def test_calibrated_qd_selects_unique_batch():
    config = load_config("configs/demo_quick.yaml")
    config.acquisition.strategy = "CALIBRATED_QD"
    candidates = pd.DataFrame({"Variant": ["RACS", "MEWY", "SELY"]})
    result = rank_and_select_candidates(
        candidates=candidates,
        training_variants=["RELY", "MELY"],
        prediction=_prediction(),
        calibration=_calibration(),
        config=config,
        top_n=3,
    )
    assert len(result.selected) == 3
    assert result.selected["Variant"].is_unique
    assert list(result.selected["Selection_rank"]) == [1, 2, 3]
