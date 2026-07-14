from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muse.workflow import recommend_round


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a controlled MUSE surrogate/acquisition comparison matrix."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--surrogates",
        nargs="+",
        default=["MUSE", "gp", "dkl"],
    )
    parser.add_argument(
        "--acquisitions",
        nargs="+",
        default=["MUSE", "CALIBRATED_QD", "UCB"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for surrogate in args.surrogates:
        for acquisition in args.acquisitions:
            name = f"{surrogate}__{acquisition}"
            output = root / name
            print(f"Running {name} ...")
            ranking, selected = recommend_round(
                config_path=args.config,
                training_csv=args.training,
                round_id=args.round,
                output_dir=output,
                top_n=args.top_n,
                surrogate=surrogate,
                acquisition=acquisition,
            )
            rows.append(
                {
                    "surrogate": surrogate,
                    "acquisition": acquisition,
                    "candidate_count": len(ranking),
                    "selected_count": len(selected),
                    "top_variant": selected.iloc[0]["Variant"],
                    "top_predicted_objective": selected.iloc[0]["Predicted_objective"],
                    "top_acquisition_score": selected.iloc[0]["Acquisition_score"],
                    "output_dir": str(output),
                }
            )
    pd.DataFrame(rows).to_csv(root / "method_matrix_summary.csv", index=False)
    print(f"Saved comparison summary to {root / 'method_matrix_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
