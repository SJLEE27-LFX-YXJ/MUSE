from pathlib import Path

import pandas as pd

from muse.candidate_space import build_candidate_space
from muse.config import load_config
from muse.data import load_experiments


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "lkadh_muse.yaml"
CAMPAIGN = ROOT / "published_results" / "LKADH_MUSE_campaign"


def test_four_round_candidate_pools_are_distinct_and_cover_campaign_candidates():
    config = load_config(CONFIG)
    training_files = {
        1: CAMPAIGN / "training_initial_only.csv",
        2: CAMPAIGN / "training_through_round_1.csv",
        3: CAMPAIGN / "training_through_round_2.csv",
        4: CAMPAIGN / "training_through_round_3.csv",
    }
    expected_counts = {1: 157757, 2: 47644, 3: 1805, 4: 933}
    seen_signatures = set()
    observed_counts = {}

    for round_id in range(1, 5):
        training = load_experiments(training_files[round_id], config, require_labels=False)
        pool = build_candidate_space(training, config, round_id)
        selected = pd.read_csv(
            CAMPAIGN / "rounds" / f"round_{round_id}_MUSE_complete_results.csv"
        )["Variant"].astype(str)

        variants = set(pool[config.data.variant_column].astype(str))
        assert len(pool) == expected_counts[round_id]
        observed_counts[round_id] = len(pool)
        assert set(selected).issubset(variants)
        assert variants.isdisjoint(set(training[config.data.variant_column].astype(str)))
        assert {"Candidate_family", "Generation_rule", "Mutation_count"}.issubset(pool.columns)

        signature = tuple(sorted(pool["Candidate_family"].unique()))
        assert signature not in seen_signatures
        seen_signatures.add(signature)

    # The final campaign stage is a local-refinement step and must remain
    # narrower than the preceding exploitation pool.
    assert observed_counts[4] < observed_counts[3]
