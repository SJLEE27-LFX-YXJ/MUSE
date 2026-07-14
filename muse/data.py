from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

from .config import MUSEConfig, CANONICAL_AAS


def _validate_variant(variant: str, config: MUSEConfig) -> str:
    variant = str(variant).strip().upper()
    if len(variant) != len(config.positions):
        raise ValueError(
            f"Variant {variant!r} has length {len(variant)}; expected {len(config.positions)}."
        )
    invalid = sorted(set(variant) - set(CANONICAL_AAS))
    if invalid:
        raise ValueError(f"Variant {variant!r} contains invalid residues: {invalid}")
    for i, aa in enumerate(variant):
        if aa not in config.allowed_residues[i]:
            raise ValueError(
                f"Variant {variant!r} uses residue {aa} at site {config.positions[i]}, "
                "which is outside the configured candidate alphabet."
            )
    return variant


def load_experiments(path: str | Path, config: MUSEConfig, require_labels: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    vcol = config.data.variant_column
    ycol = config.data.objective_column
    if vcol not in frame.columns:
        aliases = [c for c in ("Variant", "Combo", "variant", "combo") if c in frame.columns]
        if len(aliases) == 1:
            frame = frame.rename(columns={aliases[0]: vcol})
        else:
            raise ValueError(f"Missing variant column {vcol!r} in {path}.")
    if ycol not in frame.columns:
        aliases = [c for c in ("ee", "Diff", "fitness", "Fitness") if c in frame.columns]
        if len(aliases) == 1:
            frame = frame.rename(columns={aliases[0]: ycol})
        elif require_labels:
            raise ValueError(f"Missing objective column {ycol!r} in {path}.")

    frame[vcol] = frame[vcol].map(lambda x: _validate_variant(x, config))
    if ycol in frame.columns:
        frame[ycol] = pd.to_numeric(frame[ycol], errors="coerce")
    elif require_labels:
        raise ValueError(f"No objective labels found in {path}.")

    frame = resolve_duplicates(frame, config)
    if require_labels:
        labelled = frame.loc[frame[ycol].notna()].copy()
        if labelled.empty:
            raise ValueError(f"No usable objective labels remain in {path}.")
        return labelled.reset_index(drop=True)
    return frame.reset_index(drop=True)


def resolve_duplicates(frame: pd.DataFrame, config: MUSEConfig) -> pd.DataFrame:
    vcol = config.data.variant_column
    ycol = config.data.objective_column
    duplicates = frame[vcol].duplicated(keep=False)
    if not duplicates.any():
        return frame
    policy = config.data.duplicate_policy.lower()
    duplicated_variants = sorted(frame.loc[duplicates, vcol].unique())
    if policy == "error":
        raise ValueError(
            "Duplicate variants were found. Resolve them explicitly or change data.duplicate_policy. "
            f"Examples: {duplicated_variants[:10]}"
        )
    if policy in {"first", "last"}:
        return frame.drop_duplicates(vcol, keep=policy)
    if policy not in {"mean", "median"}:
        raise ValueError(f"Unsupported duplicate policy: {policy}")

    numeric_cols = frame.select_dtypes(include=[np.number]).columns.tolist()
    agg_numeric = policy
    aggregation = {col: agg_numeric for col in numeric_cols}
    for col in frame.columns:
        if col not in aggregation and col != vcol:
            aggregation[col] = "first"
    return frame.groupby(vcol, as_index=False).agg(aggregation)


def save_experiments(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
