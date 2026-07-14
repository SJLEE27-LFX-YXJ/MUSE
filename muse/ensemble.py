from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import MUSEConfig
from .model import MUSECoreModel, encode_variants


@dataclass
class EnsemblePrediction:
    mean: np.ndarray
    raw_std: np.ndarray
    member_predictions: np.ndarray


@dataclass
class CalibrationResult:
    factor: float
    oob_rmse: float
    mean_oob_raw_std: float
    valid_oob_samples: int
    fallback_used: bool


@dataclass
class TrainedEnsemble:
    models: list[MUSECoreModel]
    target_mean: float
    target_std: float
    calibration: CalibrationResult
    config: MUSEConfig
    ablation: str

    def predict(self, variants: list[str]) -> EnsemblePrediction:
        member_preds: list[np.ndarray] = []
        residue_ids, delta, mask = encode_variants(variants, self.config)
        batch_size = self.config.model.inference_batch_size
        for model in self.models:
            model.eval()
            device = next(model.parameters()).device
            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(variants), batch_size):
                    stop = start + batch_size
                    pred_z = model(
                        residue_ids[start:stop].to(device),
                        delta[start:stop].to(device),
                        mask[start:stop].to(device),
                    )
                    pred = pred_z.cpu().numpy() * self.target_std + self.target_mean
                    chunks.append(pred)
            member_preds.append(np.concatenate(chunks))
        matrix = np.stack(member_preds, axis=0)
        ddof = 1 if matrix.shape[0] > 1 else 0
        return EnsemblePrediction(
            mean=matrix.mean(axis=0),
            raw_std=matrix.std(axis=0, ddof=ddof),
            member_predictions=matrix,
        )


def _select_device(config: MUSEConfig) -> torch.device:
    requested = config.model.device.lower()
    if requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        torch.set_num_threads(max(1, int(config.model.cpu_threads)))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} was requested, but CUDA is unavailable.")
    return torch.device(requested)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bootstrap_indices(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    train_idx = rng.integers(0, n, size=n, endpoint=False)
    used = np.zeros(n, dtype=bool)
    used[np.unique(train_idx)] = True
    oob_idx = np.flatnonzero(~used)
    return train_idx, oob_idx


def _fallback_validation_indices(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1701)
    count = max(1, int(round(0.20 * n)))
    return np.sort(rng.choice(n, size=min(count, n), replace=False))


def _train_one_model(
    residue_ids: torch.Tensor,
    delta: torch.Tensor,
    mask: torch.Tensor,
    y_z: torch.Tensor,
    config: MUSEConfig,
    seed: int,
    bootstrap_idx: np.ndarray,
    validation_idx: np.ndarray,
    ablation: str,
) -> MUSECoreModel:
    _set_seed(seed)
    device = _select_device(config)
    model = MUSECoreModel(config, ablation=ablation).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.model.learning_rate,
        weight_decay=config.model.weight_decay,
    )
    loss_fn = nn.HuberLoss(delta=config.model.huber_delta)

    train_tensors = TensorDataset(
        residue_ids[bootstrap_idx],
        delta[bootstrap_idx],
        mask[bootstrap_idx],
        y_z[bootstrap_idx],
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_tensors,
        batch_size=min(config.model.batch_size, len(train_tensors)),
        shuffle=True,
        generator=generator,
    )

    best_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    patience_left = config.model.patience
    val_idx_tensor = torch.as_tensor(validation_idx, dtype=torch.long)

    for _epoch in range(config.model.max_epochs):
        model.train()
        for r_batch, d_batch, m_batch, y_batch in loader:
            r_batch = r_batch.to(device)
            d_batch = d_batch.to(device)
            m_batch = m_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(r_batch, d_batch, m_batch)
            loss = loss_fn(pred, y_batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MUSE training loss encountered.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(
                residue_ids[val_idx_tensor].to(device),
                delta[val_idx_tensor].to(device),
                mask[val_idx_tensor].to(device),
            )
            val_loss = float(loss_fn(pred_val, y_z[val_idx_tensor].to(device)).cpu())
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = config.model.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is None:
        raise RuntimeError("MUSE training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model


def train_ensemble(
    variants: list[str],
    targets: np.ndarray,
    config: MUSEConfig,
    ablation: str = "full",
    output_dir: str | Path | None = None,
) -> TrainedEnsemble:
    targets = np.asarray(targets, dtype=np.float32)
    if len(variants) != len(targets):
        raise ValueError("Variant and target counts do not match.")
    if len(variants) < 5:
        raise ValueError("At least five labelled variants are required for MUSE ensemble training.")

    target_mean = float(targets.mean())
    target_std = float(targets.std(ddof=0))
    if target_std < 1e-8:
        target_std = 1.0
    y_z = torch.tensor((targets - target_mean) / target_std, dtype=torch.float32)
    residue_ids, delta, mask = encode_variants(variants, config)

    models: list[MUSECoreModel] = []
    oob_predictions: list[list[float]] = [[] for _ in variants]
    fallback_used = False

    for member in range(config.model.ensemble_size):
        seed = int(config.model.seeds[member])
        rng = np.random.default_rng(seed)
        bootstrap_idx, oob_idx = _bootstrap_indices(len(variants), rng)
        validation_idx = oob_idx
        if len(validation_idx) == 0:
            validation_idx = _fallback_validation_indices(len(variants), seed)
            fallback_used = True
        model = _train_one_model(
            residue_ids,
            delta,
            mask,
            y_z,
            config,
            seed,
            bootstrap_idx,
            validation_idx,
            ablation,
        )
        models.append(model)

        if len(oob_idx) > 0:
            device = next(model.parameters()).device
            idx_tensor = torch.as_tensor(oob_idx, dtype=torch.long)
            with torch.no_grad():
                pred_z = model(
                    residue_ids[idx_tensor].to(device),
                    delta[idx_tensor].to(device),
                    mask[idx_tensor].to(device),
                ).cpu().numpy()
            pred = pred_z * target_std + target_mean
            for idx, value in zip(oob_idx.tolist(), pred.tolist()):
                oob_predictions[idx].append(float(value))

    valid_indices: list[int] = []
    oob_means: list[float] = []
    oob_stds: list[float] = []
    for idx, predictions in enumerate(oob_predictions):
        if len(predictions) >= 2:
            valid_indices.append(idx)
            oob_means.append(float(np.mean(predictions)))
            oob_stds.append(float(np.std(predictions, ddof=1)))

    if len(valid_indices) < max(3, int(0.10 * len(variants))):
        # Internal-validation fallback allowed by the SI when OOB coverage is sparse.
        fallback_used = True
        matrix: list[np.ndarray] = []
        for model in models:
            device = next(model.parameters()).device
            with torch.no_grad():
                pred_z = model(
                    residue_ids.to(device), delta.to(device), mask.to(device)
                ).cpu().numpy()
            matrix.append(pred_z * target_std + target_mean)
        all_preds = np.stack(matrix, axis=0)
        oob_mean_array = all_preds.mean(axis=0)
        oob_std_array = all_preds.std(axis=0, ddof=1 if all_preds.shape[0] > 1 else 0)
        valid_indices = list(range(len(variants)))
        oob_means = oob_mean_array.tolist()
        oob_stds = oob_std_array.tolist()

    observed = targets[np.asarray(valid_indices, dtype=int)]
    predicted = np.asarray(oob_means, dtype=float)
    raw_std = np.asarray(oob_stds, dtype=float)
    rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))
    mean_raw_std = float(np.mean(raw_std))
    if not np.isfinite(mean_raw_std) or mean_raw_std < 0:
        mean_raw_std = 0.0
    factor = float(rmse / (mean_raw_std + config.acquisition.epsilon))
    # Avoid numerical explosions when a tiny ensemble variance occurs in very small datasets.
    factor = float(np.clip(factor, 1e-3, 1e3))
    calibration = CalibrationResult(
        factor=factor,
        oob_rmse=rmse,
        mean_oob_raw_std=mean_raw_std,
        valid_oob_samples=len(valid_indices),
        fallback_used=fallback_used,
    )

    ensemble = TrainedEnsemble(
        models=models,
        target_mean=target_mean,
        target_std=target_std,
        calibration=calibration,
        config=config,
        ablation=ablation,
    )
    if output_dir is not None:
        save_ensemble(ensemble, output_dir)
    return ensemble


def save_ensemble(ensemble: TrainedEnsemble, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": 1,
        "target_mean": ensemble.target_mean,
        "target_std": ensemble.target_std,
        "ablation": ensemble.ablation,
        "calibration": ensemble.calibration.__dict__,
    }
    (output_dir / "ensemble_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    for idx, model in enumerate(ensemble.models):
        torch.save(model.state_dict(), output_dir / f"MUSE_member_{idx}.pt")
