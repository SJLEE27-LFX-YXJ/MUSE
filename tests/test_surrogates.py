from pathlib import Path
import numpy as np

from muse.config import load_config
from muse.data import load_experiments
from muse.surrogates import train_surrogate


def _training(config):
    frame = load_experiments("data/demo/training.csv", config)
    return frame["Variant"].tolist(), frame["ee"].to_numpy(dtype=float)


def test_gp_surrogate_smoke(tmp_path: Path):
    config = load_config("configs/demo_quick.yaml")
    config.model.surrogate = "gp"
    config.model.gp_restarts = 0
    variants, targets = _training(config)
    model = train_surrogate(variants, targets, config, output_dir=tmp_path / "gp")
    pred = model.predict(["RACS", "MEWY"])
    assert pred.mean.shape == (2,)
    assert pred.raw_std.shape == (2,)
    assert np.all(pred.raw_std >= 0)


def test_dkl_surrogate_smoke(tmp_path: Path):
    config = load_config("configs/demo_quick.yaml")
    config.model.surrogate = "dkl"
    config.model.max_epochs = 1
    config.model.patience = 1
    config.model.gp_restarts = 0
    variants, targets = _training(config)
    model = train_surrogate(variants, targets, config, output_dir=tmp_path / "dkl")
    pred = model.predict(["RACS", "MEWY"])
    assert pred.mean.shape == (2,)
    assert pred.raw_std.shape == (2,)
    assert np.all(pred.raw_std >= 0)
