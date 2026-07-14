# Published LKADH MUSE campaign results

This directory contains the complete candidate-level records from the four-round LKADH MUSE campaign.

## Contents

- `rounds/round_1_MUSE_complete_results.csv` through `round_4_MUSE_complete_results.csv`: the 20 selected variants per round, including the pre-experimental predicted ee, MUSE score, experimentally measured ee, yield, and the manuscript-level hit indicator (`experimental ee > 75%`).
- `LKADH_MUSE_all_80_recommendations.csv`: all 80 MUSE-selected variants in one file.
- `LKADH_MUSE_round_summary.csv`: round-wise best variant, best experimental ee, hit count, hit rate, and cumulative hit rate.
- `wet_lab_updates/`: minimal `Variant,Yield,ee` files compatible with the `run_muse.py update` command.
- `training_initial_only.csv` and `training_through_round_1.csv` ... `training_through_round_4.csv`: cumulative measured-label snapshots for closed-loop replay and auditing.
- `provenance.json`: campaign and integrity metadata.

## Interpretation

The predicted ee and MUSE score are pre-experimental ranking quantities. The experimental ee and yield columns are wet-lab measurements obtained after each batch was selected. Only labels from completed earlier rounds should be used to train the next round.

The four-character variant code reports residues at positions 96, 145, 153, and 190, respectively. The manuscript-level hit criterion is `experimental ee > 75%`.

## Integrity checks

- 20 candidates per round; 80 candidates total.
- No duplicate variant across the four MUSE batches.
- Hit counts: 7, 11, 14, and 18 for rounds 1-4.
- Total hits: 50/80; cumulative hit rate: 62.5%.
- Best variants: REMW (86.7%), RCMW (88.7%), RCCS (93.4%), and RACS (99.0%).

