from __future__ import annotations

import argparse
from pathlib import Path

from .config import ACQUISITION_CHOICES, SURROGATE_CHOICES
from .model import ABLATIONS
from .workflow import recommend_round, merge_experimental_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="MUSE",
        description=(
            "Mutation-guided uncertainty-aware search for protein engineering. "
            "The article-defined MUSE model is the default, while GP, DKL, "
            "DNN and alternative acquisition policies remain available as controlled options."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    recommend = sub.add_parser("recommend", help="Train a surrogate and recommend one wet-lab batch.")
    recommend.add_argument("--config", required=True)
    recommend.add_argument("--training", required=True)
    recommend.add_argument("--round", type=int, required=True)
    recommend.add_argument("--output", required=True)
    recommend.add_argument("--top-n", type=int, default=None)
    recommend.add_argument("--ablation", choices=sorted(ABLATIONS), default="full")
    recommend.add_argument(
        "--surrogate",
        choices=sorted(SURROGATE_CHOICES),
        default=None,
        help="Override model.surrogate from YAML for this run.",
    )
    recommend.add_argument(
        "--acquisition",
        choices=sorted(ACQUISITION_CHOICES),
        default=None,
        help="Override acquisition.strategy from YAML for this run.",
    )

    update = sub.add_parser("update", help="Append newly measured wet-lab results.")
    update.add_argument("--config", required=True)
    update.add_argument("--training", required=True)
    update.add_argument("--results", required=True)
    update.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "recommend":
        ranking, selected = recommend_round(
            config_path=args.config,
            training_csv=args.training,
            round_id=args.round,
            output_dir=args.output,
            ablation=args.ablation,
            top_n=args.top_n,
            surrogate=args.surrogate,
            acquisition=args.acquisition,
        )
        print(f"MUSE ranked {len(ranking):,} untested variants.")
        print(
            f"Saved {len(selected)} recommendations to "
            f"{Path(args.output) / 'MUSE_recommendations.csv'}"
        )
        return 0
    if args.command == "update":
        merged = merge_experimental_results(
            config_path=args.config,
            training_csv=args.training,
            results_csv=args.results,
            output_csv=args.output,
        )
        print(f"Saved {len(merged)} cumulative experimental records to {args.output}")
        return 0
    raise AssertionError("Unreachable command")
