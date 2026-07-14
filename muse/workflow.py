from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import shutil
import pandas as pd

from .acquisition import rank_and_select_candidates
from .candidate_space import build_candidate_space
from .config import MUSEConfig, load_config
from .data import load_experiments, save_experiments
from .surrogates import train_surrogate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_space_manifest(config: MUSEConfig, round_id: int, count: int) -> dict:
    rule = config.rounds.get(round_id)
    if rule is None:
        return {"source": "default_global_pattern", "candidate_count": count}
    payload = {
        "pool_name": rule.pool_name,
        "candidate_count": count,
        "min_mutations_from_wt": rule.min_mutations_from_wt,
        "max_mutations_from_wt": rule.max_mutations_from_wt,
    }
    if rule.candidate_csv:
        path = Path(rule.candidate_csv)
        payload.update(
            {
                "source": "candidate_csv",
                "file": path.name,
                "sha256": _sha256(path),
            }
        )
    else:
        patterns = list(rule.patterns)
        if rule.pattern is not None:
            patterns.insert(0, rule.pattern)
        payload.update({"source": "pattern_templates", "patterns": patterns})
    return payload


def _acquisition_formula(config: MUSEConfig) -> str:
    name = config.acquisition.strategy.upper()
    if name == "MUSE":
        return (
            f"A={config.acquisition.alpha_mean:.6g}*mu_norm+"
            f"{config.acquisition.beta_uncertainty:.6g}*sigma_cal_norm+"
            f"{config.acquisition.gamma_phi:.6g}*Phi_norm"
        )
    if name == "CALIBRATED_QD":
        return (
            "A=mu_norm+sqrt(xi)*sigma_cal_norm+0.5*lambda_D*diversity+"
            "lambda_D*submodular_gain-lambda_R*redundancy+qd_phi_weight*Phi_norm"
        )
    if name == "DIVERSITY_UCB":
        return "A=mu_norm+sqrt(xi)*sigma_cal_norm+lambda_D*diversity"
    if name == "UCB":
        return "A=mu+sqrt(xi)*sigma_cal"
    if name == "GREEDY":
        return "A=mu"
    if name == "THOMPSON_SAMPLING":
        return "A=one posterior/ensemble sample"
    if name == "RANDOM":
        return "A=random uniform score"
    return name


def recommend_round(
    config_path: str | Path,
    training_csv: str | Path,
    round_id: int,
    output_dir: str | Path,
    ablation: str = "full",
    top_n: int | None = None,
    surrogate: str | None = None,
    acquisition: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_config(config_path)
    if surrogate is not None:
        config.model.surrogate = surrogate
    if acquisition is not None:
        config.acquisition.strategy = acquisition.upper()
    config.validate()

    # Candidate availability is based on every experimentally tested record,
    # including records with an unavailable objective. Supervised fitting uses
    # only rows with a usable objective label.
    training_all = load_experiments(training_csv, config, require_labels=False)
    vcol = config.data.variant_column
    ycol = config.data.objective_column
    training = training_all.loc[training_all[ycol].notna()].reset_index(drop=True)
    if training.empty:
        raise ValueError("The training file contains no usable objective labels.")
    candidates = build_candidate_space(training_all, config, round_id)

    output_dir = Path(output_dir)
    model_dir = output_dir / "model"
    output_dir.mkdir(parents=True, exist_ok=True)

    fitted = train_surrogate(
        variants=training[vcol].astype(str).tolist(),
        targets=training[ycol].to_numpy(dtype=float),
        config=config,
        ablation=ablation,
        output_dir=model_dir,
    )
    prediction = fitted.predict(candidates[vcol].astype(str).tolist())
    budget = top_n if top_n is not None else config.acquisition.selected_per_round
    acquisition_result = rank_and_select_candidates(
        candidates=candidates,
        training_variants=training_all[vcol].astype(str).tolist(),
        prediction=prediction,
        calibration=fitted.calibration,
        config=config,
        top_n=budget,
    )
    ranking = acquisition_result.ranking
    selected = acquisition_result.selected

    ranking.to_csv(output_dir / "MUSE_full_ranking.csv", index=False)
    selected.to_csv(output_dir / "MUSE_recommendations.csv", index=False)
    # Generic aliases are convenient when MUSE is used as a multi-method platform.
    ranking.to_csv(output_dir / "full_ranking.csv", index=False)
    selected.to_csv(output_dir / "recommendations.csv", index=False)
    training_all.to_csv(output_dir / "training_snapshot.csv", index=False)
    training.to_csv(output_dir / "supervised_training_snapshot.csv", index=False)
    candidates.to_csv(output_dir / "candidate_space_snapshot.csv", index=False)
    shutil.copy2(config_path, output_dir / "config_snapshot.yaml")

    manifest = {
        "framework": "MUSE",
        "project_name": config.project_name,
        "round": round_id,
        "surrogate": fitted.name,
        "ablation": ablation if fitted.name == "MUSE" else None,
        "acquisition_strategy": config.acquisition.strategy,
        "training_records": int(len(training_all)),
        "supervised_training_records": int(len(training)),
        "candidate_records": int(len(candidates)),
        "candidate_space": _candidate_space_manifest(config, round_id, len(candidates)),
        "selected_records": int(len(selected)),
        "acquisition": {
            "formula": _acquisition_formula(config),
            **asdict(config.acquisition),
        },
        "model": asdict(config.model),
        "calibration": asdict(fitted.calibration),
        "objective_column": ycol,
        "variant_column": vcol,
        "label_timing": (
            "Only experimentally measured labels present in the supplied training file were used "
            "for model fitting and uncertainty calibration."
        ),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return ranking, selected


def merge_experimental_results(
    config_path: str | Path,
    training_csv: str | Path,
    results_csv: str | Path,
    output_csv: str | Path,
) -> pd.DataFrame:
    config = load_config(config_path)
    # Load with require_labels=False first so an n.d. experimental record can be retained.
    training = load_experiments(training_csv, config, require_labels=False)
    results = load_experiments(results_csv, config, require_labels=False)
    vcol = config.data.variant_column
    ycol = config.data.objective_column

    overlap = sorted(set(training[vcol]) & set(results[vcol]))
    if overlap:
        raise ValueError(
            "Experimental update contains variants already present in the training set: "
            f"{overlap[:10]}"
        )
    if ycol not in results.columns or results[ycol].notna().sum() == 0:
        raise ValueError("The update file contains no usable experimental objective values.")
    merged = pd.concat([training, results], ignore_index=True, sort=False)
    save_experiments(merged, output_csv)
    return merged
