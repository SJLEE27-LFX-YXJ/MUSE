from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muse.candidate_space import build_candidate_space
from muse.config import load_config
from muse.data import load_experiments


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the four round-specific LKADH MUSE candidate pools."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "lkadh_candidate_pool_rules.yaml"),
    )
    parser.add_argument(
        "--campaign-dir",
        default=str(ROOT / "published_results" / "LKADH_MUSE_campaign"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "LKADH" / "candidate_pools"),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    campaign_dir = Path(args.campaign_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_files = {
        1: campaign_dir / "training_initial_only.csv",
        2: campaign_dir / "training_through_round_1.csv",
        3: campaign_dir / "training_through_round_2.csv",
        4: campaign_dir / "training_through_round_3.csv",
    }
    result_files = {
        r: campaign_dir / "rounds" / f"round_{r}_MUSE_complete_results.csv"
        for r in range(1, 5)
    }

    manifest: dict[str, object] = {
        "framework": "MUSE",
        "project": "LKADH",
        "config": Path(args.config).name,
        "rounds": {},
    }

    for round_id in range(1, 5):
        training = load_experiments(training_files[round_id], config, require_labels=False)
        pool = build_candidate_space(training, config, round_id)
        pool = pool.sort_values(
            ["Candidate_family", config.data.variant_column], kind="mergesort"
        ).reset_index(drop=True)
        pool.insert(0, "Pool_index", range(1, len(pool) + 1))
        output = output_dir / f"round_{round_id}_candidate_pool.csv"
        pool.to_csv(output, index=False)

        selected = pd.read_csv(result_files[round_id])["Variant"].astype(str)
        pool_variants = set(pool[config.data.variant_column].astype(str))
        missing = sorted(set(selected) - pool_variants)
        if missing:
            raise RuntimeError(
                f"Round {round_id} pool does not contain campaign candidates: {missing}"
            )

        rule = config.rounds[round_id]
        manifest["rounds"][str(round_id)] = {
            "pool_name": rule.pool_name,
            "patterns": rule.patterns,
            "tested_records_available_before_round": int(len(training)),
            "supervised_records_available_before_round": int(training[config.data.objective_column].notna().sum()),
            "candidate_count": int(len(pool)),
            "campaign_candidates_covered": int(len(selected)),
            "campaign_candidates_missing": missing,
            "sha256": sha256(output),
            "file": output.name,
        }

    manifest_path = output_dir / "candidate_pool_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
