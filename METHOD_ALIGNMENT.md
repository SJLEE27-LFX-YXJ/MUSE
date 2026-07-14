# Mapping between the SI-defined MUSE method and this code

| SI-defined element | Implementation |
|---|---|
| Four mutation sites treated as tokens | `muse/model.py::MUSECoreModel` |
| Residue-token embedding | `residue_embedding` |
| Mutation-delta embedding | `delta_projection` |
| Mutation-mask embedding | `mask_embedding` |
| Positional encoding | `position_embedding` |
| One MUSE attention-encoder layer, d_model 32, four heads, FFN 64 | `configs/lkadh_muse.yaml` |
| Attention-based pooling | `pool_gate` |
| Pairwise mutation-interaction summary | `_pairwise_summary` |
| Five independently initialized members | `muse/ensemble.py::train_ensemble` |
| Huber loss, AdamW, lr 1e-3, batch 16, max 500, patience 50 | configuration and `_train_one_model` |
| Raw uncertainty = ensemble standard deviation | `TrainedEnsemble.predict` |
| OOB/internal-validation calibration factor | `muse/ensemble.py` |
| Six physicochemical residue-change descriptors | `muse/descriptors.py` |
| Structural proximity weighting | `structural_proximity_weights` |
| Round-wise min-max normalization | `muse/acquisition.py::minmax` |
| Fixed 0.50/0.30/0.20 acquisition | `rank_and_select_candidates`, strategy `MUSE` |
| Four round-specific candidate spaces | `data/LKADH/candidate_pools/`, `configs/lkadh_candidate_pool_rules.yaml` |
| Candidate-pool reconstruction and integrity validation | `scripts/build_lkadh_candidate_pools.py` |
| Top 20 untested candidates | `recommend_round` |
| Wet-lab labels added only after testing | `merge_experimental_results` |
| MUSE internal ablations | `muse/model.py::ABLATIONS` |

## Optional method variants

The following are retained as explicit alternatives rather than being silently mixed into the manuscript-defined MUSE configuration:

- GP, DKL, DNN ensemble, random forest and boosting ensemble surrogates;
- CALIBRATED_QD, UCB, diversity-UCB, greedy, Thompson sampling and random acquisitions.

The primary manuscript configuration remains:

```yaml
model:
  surrogate: MUSE
acquisition:
  strategy: MUSE
```

`CALIBRATED_QD` retains novelty, submodular diversity gain and intra-batch redundancy control, but these terms are not part of the primary MUSE score. Every run records the chosen surrogate and acquisition policy in `run_manifest.json`.

Candidate-space constraints are explicit in YAML or candidate CSV files and are never inferred from filenames. The default LKADH workflow uses four fixed, checksum-tracked round-specific pools.
