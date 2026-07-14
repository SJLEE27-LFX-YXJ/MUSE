from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import random
from typing import Protocol

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.model_selection import KFold

from .config import MUSEConfig
from .ensemble import (
    CalibrationResult,
    EnsemblePrediction,
    TrainedEnsemble,
    train_ensemble,
)
from .features import one_hot_features


class SurrogateModel(Protocol):
    name: str
    calibration: CalibrationResult

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        ...


@dataclass
class MUSESurrogate:
    ensemble: TrainedEnsemble
    name: str = "MUSE"

    @property
    def calibration(self) -> CalibrationResult:
        return self.ensemble.calibration

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        return self.ensemble.predict(variants)


@dataclass
class DenseMember:
    model: nn.Module
    target_mean: float
    target_std: float


@dataclass
class DenseEnsembleSurrogate:
    members: list[DenseMember]
    config: MUSEConfig
    calibration: CalibrationResult
    name: str = "dnn_ensemble"

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        x = torch.tensor(one_hot_features(variants, self.config), dtype=torch.float32)
        matrix: list[np.ndarray] = []
        batch = self.config.model.inference_batch_size
        for member in self.members:
            member.model.eval()
            device = next(member.model.parameters()).device
            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(variants), batch):
                    pred_z = member.model(x[start : start + batch].to(device)).squeeze(-1)
                    pred = pred_z.cpu().numpy() * member.target_std + member.target_mean
                    chunks.append(pred)
            matrix.append(np.concatenate(chunks))
        preds = np.stack(matrix, axis=0)
        ddof = 1 if len(matrix) > 1 else 0
        return EnsemblePrediction(
            mean=preds.mean(axis=0),
            raw_std=preds.std(axis=0, ddof=ddof),
            member_predictions=preds,
        )


@dataclass
class SklearnGPSurrogate:
    model: GaussianProcessRegressor
    config: MUSEConfig
    calibration: CalibrationResult
    name: str = "gp"

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        x = one_hot_features(variants, self.config)
        batch = self.config.model.inference_batch_size
        means: list[np.ndarray] = []
        stds: list[np.ndarray] = []
        for start in range(0, len(x), batch):
            mean, std = self.model.predict(x[start : start + batch], return_std=True)
            means.append(np.asarray(mean, dtype=float))
            stds.append(np.asarray(std, dtype=float))
        mean = np.concatenate(means)
        raw_std = np.concatenate(stds)
        # One GP posterior; TS draws from Normal(mean, std) when requested.
        return EnsemblePrediction(
            mean=mean,
            raw_std=raw_std,
            member_predictions=mean[None, :],
        )


@dataclass
class DKLMember:
    feature_net: nn.Module
    gp: GaussianProcessRegressor


@dataclass
class DKLSurrogate:
    members: list[DKLMember]
    config: MUSEConfig
    calibration: CalibrationResult
    name: str = "dkl"

    def _predict_member(self, member: DKLMember, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        device = next(member.feature_net.parameters()).device
        member.feature_net.eval()
        batch = self.config.model.inference_batch_size
        means: list[np.ndarray] = []
        stds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x), batch):
                xb = torch.tensor(x[start : start + batch], dtype=torch.float32, device=device)
                z = member.feature_net.encode(xb).cpu().numpy()
                mean, std = member.gp.predict(z, return_std=True)
                means.append(np.asarray(mean, dtype=float))
                stds.append(np.asarray(std, dtype=float))
        return np.concatenate(means), np.concatenate(stds)

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        x = one_hot_features(variants, self.config)
        member_means: list[np.ndarray] = []
        member_vars: list[np.ndarray] = []
        for member in self.members:
            mean, std = self._predict_member(member, x)
            member_means.append(mean)
            member_vars.append(np.square(std))
        means = np.stack(member_means, axis=0)
        variances = np.stack(member_vars, axis=0)
        between = means.var(axis=0, ddof=1 if len(self.members) > 1 else 0)
        within = variances.mean(axis=0)
        total_std = np.sqrt(np.maximum(between + within, 0.0))
        return EnsemblePrediction(
            mean=means.mean(axis=0),
            raw_std=total_std,
            member_predictions=means,
        )


@dataclass
class RandomForestSurrogate:
    model: RandomForestRegressor
    config: MUSEConfig
    calibration: CalibrationResult
    name: str = "random_forest"

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        x = one_hot_features(variants, self.config)
        matrix = np.stack([tree.predict(x) for tree in self.model.estimators_], axis=0)
        return EnsemblePrediction(
            mean=matrix.mean(axis=0),
            raw_std=matrix.std(axis=0, ddof=1 if matrix.shape[0] > 1 else 0),
            member_predictions=matrix,
        )


@dataclass
class BoostingEnsembleSurrogate:
    models: list[GradientBoostingRegressor]
    config: MUSEConfig
    calibration: CalibrationResult
    name: str = "boosting_ensemble"

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        x = one_hot_features(variants, self.config)
        matrix = np.stack([model.predict(x) for model in self.models], axis=0)
        return EnsemblePrediction(
            mean=matrix.mean(axis=0),
            raw_std=matrix.std(axis=0, ddof=1 if matrix.shape[0] > 1 else 0),
            member_predictions=matrix,
        )


class _DenseNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(current, hidden), nn.GELU(), nn.Dropout(dropout)])
            current = hidden
        layers.append(nn.Linear(current, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class _DKLFeatureNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(current, hidden), nn.GELU(), nn.Dropout(dropout)])
            current = hidden
        layers.extend([nn.Linear(current, latent_dim), nn.LayerNorm(latent_dim)])
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(latent_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def _select_device(config: MUSEConfig) -> torch.device:
    requested = config.model.device.lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} was requested, but CUDA is unavailable.")
    if requested == "cpu":
        torch.set_num_threads(max(1, int(config.model.cpu_threads)))
    return torch.device(requested)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bootstrap_indices(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx = rng.integers(0, n, size=n, endpoint=False)
    used = np.zeros(n, dtype=bool)
    used[np.unique(train_idx)] = True
    return train_idx, np.flatnonzero(~used)


def _fallback_validation_indices(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1701)
    count = min(n, max(1, int(round(0.20 * n))))
    return np.sort(rng.choice(n, size=count, replace=False))


def _calibration(
    observed: np.ndarray,
    predicted: np.ndarray,
    raw_std: np.ndarray,
    config: MUSEConfig,
    fallback_used: bool,
) -> CalibrationResult:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    raw_std = np.asarray(raw_std, dtype=float)
    rmse = float(np.sqrt(np.mean(np.square(observed - predicted))))
    mean_std = float(np.mean(np.maximum(raw_std, 0.0)))
    factor = float(rmse / (mean_std + config.acquisition.epsilon))
    factor = float(np.clip(factor, 1e-3, 1e3))
    return CalibrationResult(
        factor=factor,
        oob_rmse=rmse,
        mean_oob_raw_std=mean_std,
        valid_oob_samples=int(len(observed)),
        fallback_used=bool(fallback_used),
    )


def _generic_oob_calibration(
    targets: np.ndarray,
    oob_predictions: list[list[float]],
    full_matrix: np.ndarray,
    config: MUSEConfig,
) -> CalibrationResult:
    valid: list[int] = []
    means: list[float] = []
    stds: list[float] = []
    for idx, values in enumerate(oob_predictions):
        if len(values) >= 2:
            valid.append(idx)
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)))
    fallback = len(valid) < max(3, int(0.10 * len(targets)))
    if fallback:
        valid = list(range(len(targets)))
        means = full_matrix.mean(axis=0).tolist()
        stds = full_matrix.std(axis=0, ddof=1 if full_matrix.shape[0] > 1 else 0).tolist()
    return _calibration(
        targets[np.asarray(valid, dtype=int)],
        np.asarray(means),
        np.asarray(stds),
        config,
        fallback_used=fallback,
    )


def _train_torch_regressor(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    bootstrap_idx: np.ndarray,
    validation_idx: np.ndarray,
    config: MUSEConfig,
    seed: int,
) -> tuple[nn.Module, float, float]:
    _set_seed(seed)
    device = _select_device(config)
    target_mean = float(np.mean(y[bootstrap_idx]))
    target_std = float(np.std(y[bootstrap_idx], ddof=0))
    if target_std < 1e-8:
        target_std = 1.0
    y_z = (y - target_mean) / target_std
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y_z, dtype=torch.float32)
    dataset = TensorDataset(xt[bootstrap_idx], yt[bootstrap_idx])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=min(config.model.batch_size, len(dataset)),
        shuffle=True,
        generator=generator,
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.model.learning_rate,
        weight_decay=config.model.weight_decay,
    )
    loss_fn = nn.HuberLoss(delta=config.model.huber_delta)
    val_idx = torch.tensor(validation_idx, dtype=torch.long)
    best_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    patience_left = config.model.patience
    for _ in range(config.model.max_epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb.to(device)).squeeze(-1)
            loss = loss_fn(pred, yb.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite neural-surrogate loss encountered.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(xt[val_idx].to(device)).squeeze(-1)
            val_loss = float(loss_fn(val_pred, yt[val_idx].to(device)).cpu())
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = config.model.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is None:
        raise RuntimeError("Neural surrogate did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, target_mean, target_std


def _predict_dense_model(
    model: nn.Module,
    x: np.ndarray,
    target_mean: float,
    target_std: float,
) -> np.ndarray:
    device = next(model.parameters()).device
    with torch.no_grad():
        pred_z = model(torch.tensor(x, dtype=torch.float32, device=device)).squeeze(-1)
    return pred_z.cpu().numpy() * target_std + target_mean


def _make_gp(config: MUSEConfig, seed: int) -> GaussianProcessRegressor:
    feature_scale = 1.0
    if config.model.gp_kernel.lower() == "matern":
        base = Matern(length_scale=feature_scale, nu=2.5)
    else:
        base = RBF(length_scale=feature_scale)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(
        noise_level=max(config.model.gp_alpha, 1e-8),
        noise_level_bounds=(1e-8, 1e1),
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=config.model.gp_alpha,
        normalize_y=True,
        n_restarts_optimizer=config.model.gp_restarts,
        random_state=seed,
    )


def train_dnn_ensemble(
    variants: list[str], targets: np.ndarray, config: MUSEConfig, output_dir: Path | None
) -> DenseEnsembleSurrogate:
    x = one_hot_features(variants, config)
    y = np.asarray(targets, dtype=float)
    members: list[DenseMember] = []
    oob: list[list[float]] = [[] for _ in variants]
    full_preds: list[np.ndarray] = []
    for member_idx in range(config.model.ensemble_size):
        seed = int(config.model.seeds[member_idx])
        bootstrap, oob_idx = _bootstrap_indices(len(y), seed)
        val_idx = oob_idx if len(oob_idx) else _fallback_validation_indices(len(y), seed)
        model = _DenseNet(x.shape[1], config.model.dnn_hidden_dims, config.model.dropout)
        model, mean, std = _train_torch_regressor(
            model, x, y, bootstrap, val_idx, config, seed
        )
        member = DenseMember(model=model, target_mean=mean, target_std=std)
        members.append(member)
        all_pred = _predict_dense_model(model, x, mean, std)
        full_preds.append(all_pred)
        for idx in oob_idx.tolist():
            oob[idx].append(float(all_pred[idx]))
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), output_dir / f"dnn_member_{member_idx}.pt")
    matrix = np.stack(full_preds, axis=0)
    calibration = _generic_oob_calibration(y, oob, matrix, config)
    return DenseEnsembleSurrogate(members=members, config=config, calibration=calibration)


def train_gp(
    variants: list[str], targets: np.ndarray, config: MUSEConfig, output_dir: Path | None
) -> SklearnGPSurrogate:
    x = one_hot_features(variants, config)
    y = np.asarray(targets, dtype=float)
    folds = min(config.model.gp_cv_folds, len(y))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=int(config.model.seeds[0]))
    cv_mean = np.empty(len(y), dtype=float)
    cv_std = np.empty(len(y), dtype=float)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x)):
        model = _make_gp(config, seed=int(config.model.seeds[0]) + fold)
        model.fit(x[train_idx], y[train_idx])
        mean, std = model.predict(x[test_idx], return_std=True)
        cv_mean[test_idx] = mean
        cv_std[test_idx] = std
    calibration = _calibration(y, cv_mean, cv_std, config, fallback_used=False)
    final = _make_gp(config, seed=int(config.model.seeds[0]))
    final.fit(x, y)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(final, output_dir / "gp.joblib")
    return SklearnGPSurrogate(model=final, config=config, calibration=calibration)


def train_dkl(
    variants: list[str], targets: np.ndarray, config: MUSEConfig, output_dir: Path | None
) -> DKLSurrogate:
    x = one_hot_features(variants, config)
    y = np.asarray(targets, dtype=float)
    members: list[DKLMember] = []
    oob_means: list[list[float]] = [[] for _ in variants]
    oob_vars: list[list[float]] = [[] for _ in variants]
    for member_idx in range(config.model.ensemble_size):
        seed = int(config.model.seeds[member_idx])
        bootstrap, oob_idx = _bootstrap_indices(len(y), seed)
        val_idx = oob_idx if len(oob_idx) else _fallback_validation_indices(len(y), seed)
        net = _DKLFeatureNet(
            x.shape[1],
            config.model.dkl_hidden_dims,
            config.model.dkl_latent_dim,
            config.model.dropout,
        )
        net, _mean, _std = _train_torch_regressor(
            net, x, y, bootstrap, val_idx, config, seed
        )
        device = next(net.parameters()).device
        with torch.no_grad():
            z_train = net.encode(
                torch.tensor(x[bootstrap], dtype=torch.float32, device=device)
            ).cpu().numpy()
        gp = _make_gp(config, seed=seed)
        gp.fit(z_train, y[bootstrap])
        member = DKLMember(feature_net=net, gp=gp)
        members.append(member)
        if len(oob_idx):
            with torch.no_grad():
                z_oob = net.encode(
                    torch.tensor(x[oob_idx], dtype=torch.float32, device=device)
                ).cpu().numpy()
            mean, std = gp.predict(z_oob, return_std=True)
            for idx, value, uncertainty in zip(oob_idx.tolist(), mean.tolist(), std.tolist()):
                oob_means[idx].append(float(value))
                oob_vars[idx].append(float(uncertainty) ** 2)
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), output_dir / f"dkl_feature_member_{member_idx}.pt")
            joblib.dump(gp, output_dir / f"dkl_gp_member_{member_idx}.joblib")

    valid: list[int] = []
    pred: list[float] = []
    std: list[float] = []
    for idx, means in enumerate(oob_means):
        if len(means) >= 2:
            valid.append(idx)
            m = np.asarray(means, dtype=float)
            v = np.asarray(oob_vars[idx], dtype=float)
            pred.append(float(m.mean()))
            total_var = float(m.var(ddof=1) + v.mean())
            std.append(math.sqrt(max(total_var, 0.0)))
    fallback = len(valid) < max(3, int(0.10 * len(y)))
    provisional = DKLSurrogate(
        members=members,
        config=config,
        calibration=CalibrationResult(1.0, 0.0, 0.0, 0, True),
    )
    if fallback:
        full = provisional.predict(variants)
        calibration = _calibration(y, full.mean, full.raw_std, config, fallback_used=True)
    else:
        calibration = _calibration(
            y[np.asarray(valid, dtype=int)], np.asarray(pred), np.asarray(std), config, False
        )
    provisional.calibration = calibration
    return provisional


def train_random_forest(
    variants: list[str], targets: np.ndarray, config: MUSEConfig, output_dir: Path | None
) -> RandomForestSurrogate:
    x = one_hot_features(variants, config)
    y = np.asarray(targets, dtype=float)
    folds = min(config.model.gp_cv_folds, len(y))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=int(config.model.seeds[0]))
    cv_mean = np.empty(len(y), dtype=float)
    cv_std = np.empty(len(y), dtype=float)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x)):
        rf = RandomForestRegressor(
            n_estimators=config.model.random_forest_estimators,
            random_state=int(config.model.seeds[0]) + fold,
            n_jobs=-1,
            max_features="sqrt",
        )
        rf.fit(x[train_idx], y[train_idx])
        matrix = np.stack([tree.predict(x[test_idx]) for tree in rf.estimators_], axis=0)
        cv_mean[test_idx] = matrix.mean(axis=0)
        cv_std[test_idx] = matrix.std(axis=0, ddof=1)
    calibration = _calibration(y, cv_mean, cv_std, config, fallback_used=False)
    final = RandomForestRegressor(
        n_estimators=config.model.random_forest_estimators,
        random_state=int(config.model.seeds[0]),
        n_jobs=-1,
        max_features="sqrt",
    )
    final.fit(x, y)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(final, output_dir / "random_forest.joblib")
    return RandomForestSurrogate(final, config, calibration)


def train_boosting_ensemble(
    variants: list[str], targets: np.ndarray, config: MUSEConfig, output_dir: Path | None
) -> BoostingEnsembleSurrogate:
    x = one_hot_features(variants, config)
    y = np.asarray(targets, dtype=float)
    models: list[GradientBoostingRegressor] = []
    oob: list[list[float]] = [[] for _ in variants]
    full_preds: list[np.ndarray] = []
    for member_idx in range(config.model.ensemble_size):
        seed = int(config.model.seeds[member_idx])
        bootstrap, oob_idx = _bootstrap_indices(len(y), seed)
        model = GradientBoostingRegressor(
            n_estimators=config.model.boosting_estimators,
            learning_rate=0.03,
            max_depth=2,
            loss="huber",
            random_state=seed,
        )
        model.fit(x[bootstrap], y[bootstrap])
        pred = model.predict(x)
        full_preds.append(pred)
        models.append(model)
        for idx in oob_idx.tolist():
            oob[idx].append(float(pred[idx]))
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, output_dir / f"boosting_member_{member_idx}.joblib")
    matrix = np.stack(full_preds, axis=0)
    calibration = _generic_oob_calibration(y, oob, matrix, config)
    return BoostingEnsembleSurrogate(models, config, calibration)


def train_surrogate(
    variants: list[str],
    targets: np.ndarray,
    config: MUSEConfig,
    ablation: str = "full",
    output_dir: str | Path | None = None,
) -> SurrogateModel:
    if len(variants) < 5:
        raise ValueError("At least five labelled variants are required for surrogate training.")
    output_path = Path(output_dir) if output_dir is not None else None
    name = config.model.surrogate
    if name == "MUSE":
        ensemble = train_ensemble(
            variants=variants,
            targets=targets,
            config=config,
            ablation=ablation,
            output_dir=output_path,
        )
        fitted: SurrogateModel = MUSESurrogate(ensemble)
    elif name == "dnn_ensemble":
        fitted = train_dnn_ensemble(variants, targets, config, output_path)
    elif name == "gp":
        fitted = train_gp(variants, targets, config, output_path)
    elif name == "dkl":
        fitted = train_dkl(variants, targets, config, output_path)
    elif name == "random_forest":
        fitted = train_random_forest(variants, targets, config, output_path)
    elif name == "boosting_ensemble":
        fitted = train_boosting_ensemble(variants, targets, config, output_path)
    else:  # validated earlier
        raise ValueError(f"Unsupported surrogate {name!r}")

    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "surrogate": fitted.name,
            "calibration": fitted.calibration.__dict__,
            "ablation": ablation if name == "MUSE" else None,
        }
        (output_path / "surrogate_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
    return fitted
