# MUSE

**MUSE (Mutation-guided Uncertainty-aware Search)** is a configurable closed-loop candidate-prioritization framework for low-data protein engineering.

The default configuration remains the article-defined MUSE method:

- five-member MUSE ensemble;
- WT-referenced residue, mutation-delta and mutation-mask representations;
- MUSE attention encoder, attention pooling and pairwise interaction summary;
- OOB/internal-validation uncertainty calibration;
- physicochemical guidance term `Phi`;
- fixed acquisition score:

```text
A(x) = 0.50*mu_norm(x) + 0.30*sigma_cal_norm(x) + 0.20*Phi_norm(x)
```

Version 2.3 also retains controlled alternative surrogates and acquisition policies. This increases engineering flexibility without changing which configuration is called the manuscript-matched MUSE model.

## Available surrogate models

Set `model.surrogate` in YAML or use `--surrogate`:

```text
MUSE                   article-defined primary model
dnn_ensemble           bootstrap deep neural ensemble
gp                     Gaussian-process regression
dkl                    neural feature extractor + GP posterior ensemble
random_forest          tree ensemble with tree-wise uncertainty
boosting_ensemble      bootstrap gradient-boosting ensemble
```

`GP` and `DKL` are implemented with PyTorch and scikit-learn, so the package does not require BoTorch or GPyTorch merely to run these options.

## Available acquisition policies

Set `acquisition.strategy` in YAML or use `--acquisition`:

```text
MUSE                  0.50 mean + 0.30 calibrated uncertainty + 0.20 Phi
CALIBRATED_QD         calibrated quality-diversity batch selection
GREEDY                predicted mean
UCB                   mean + sqrt(xi)*calibrated uncertainty
DIVERSITY_UCB         normalized UCB with sequential diversity bonus
THOMPSON_SAMPLING     one ensemble/posterior sample
RANDOM                random control
```

The retained `CALIBRATED_QD` policy uses:

```text
score = mu_norm
      + sqrt(xi)*sigma_cal_norm
      + 0.5*lambda_D*diversity
      + lambda_D*submodular_gain
      - lambda_R*redundancy
      + qd_phi_weight*Phi_norm
```

`qd_phi_weight` defaults to `0.0`, preserving the original quality-diversity form. It can be made positive for an explicitly declared hybrid policy.

## Why the default is still MUSE

Alternative models and acquisition rules are exposed for:

- protocol-matched baselines;
- sensitivity analysis;
- small-data method comparison;
- deployment on protein systems where an alternative surrogate is preferable.

For manuscript-level MUSE results, use:

```yaml
model:
  surrogate: MUSE
acquisition:
  strategy: MUSE
  alpha_mean: 0.50
  beta_uncertainty: 0.30
  gamma_phi: 0.20
```

## Package layout

```text
MUSE/
├─ run_muse.py
├─ muse/
│  ├─ model.py              # MUSE core model and internal ablations
│  ├─ ensemble.py           # MUSE ensemble and calibration
│  ├─ surrogates.py         # DNN, GP, DKL, RF and boosting alternatives
│  ├─ features.py           # portable mutation encodings
│  ├─ descriptors.py        # physicochemical descriptors and Phi
│  ├─ candidate_space.py    # round-specific candidate construction
│  ├─ acquisition.py        # MUSE and alternative acquisition policies
│  ├─ workflow.py           # recommend/update closed loop
│  └─ evaluation.py
├─ configs/
│  ├─ lkadh_muse.yaml       # article-matched default
│  ├─ lkadh_flexible.yaml   # all model/acquisition switches documented
│  ├─ lkadh_candidate_pool_rules.yaml # four pool-generation policies
│  └─ demo_quick.yaml
├─ data/
│  └─ LKADH/candidate_pools/ # explicit four-round candidate spaces
├─ published_results/
│  └─ LKADH_MUSE_campaign/   # complete four-round campaign records
├─ tests/
└─ scripts/
   └─ build_lkadh_candidate_pools.py
```


## Published LKADH campaign records

The complete candidate-level LKADH MUSE campaign results are included under:

```text
published_results/LKADH_MUSE_campaign/
```

This folder contains four round-specific CSV files, one cumulative 80-variant table, round summaries, update-compatible wet-lab files, cumulative training snapshots, and integrity checksums.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
conda env create -f environment.yml
conda activate muse
```

or:

```bash
python -m pip install -r requirements.txt
```

## Article-matched Round 1

```bash
python run_muse.py recommend \
  --config configs/lkadh_muse.yaml \
  --training data/LKADH/initial_experiments.csv \
  --round 1 \
  --output results/LKADH/muse_round1
```

## Override the surrogate or acquisition from the command line

GP with the article MUSE score:

```bash
python run_muse.py recommend \
  --config configs/lkadh_flexible.yaml \
  --training data/LKADH/initial_experiments.csv \
  --round 1 \
  --surrogate gp \
  --acquisition MUSE \
  --output results/LKADH/gp_muse_round1
```

DKL with calibrated quality-diversity selection:

```bash
python run_muse.py recommend \
  --config configs/lkadh_flexible.yaml \
  --training data/LKADH/initial_experiments.csv \
  --round 1 \
  --surrogate dkl \
  --acquisition CALIBRATED_QD \
  --output results/LKADH/dkl_qd_round1
```

MUSE model with UCB:

```bash
python run_muse.py recommend \
  --config configs/lkadh_flexible.yaml \
  --training data/LKADH/initial_experiments.csv \
  --round 1 \
  --surrogate MUSE \
  --acquisition UCB \
  --output results/LKADH/MUSE_ucb_round1
```


## Run a comparison matrix

```bash
python scripts/run_method_matrix.py \
  --config configs/lkadh_flexible.yaml \
  --training data/LKADH/initial_experiments.csv \
  --round 1 \
  --surrogates MUSE gp dkl \
  --acquisitions MUSE CALIBRATED_QD UCB \
  --top-n 20 \
  --output-root results/LKADH/method_matrix_round1
```

This writes one auditable subdirectory per method combination and a `method_matrix_summary.csv`.

## Output files

Each recommendation run writes:

```text
MUSE_full_ranking.csv
MUSE_recommendations.csv
full_ranking.csv
recommendations.csv
training_snapshot.csv
supervised_training_snapshot.csv
candidate_space_snapshot.csv
config_snapshot.yaml
run_manifest.json
model/
```

The manifest records the actual surrogate, acquisition policy, parameters, calibration diagnostics and label-timing statement used in that run.

For `CALIBRATED_QD` and `DIVERSITY_UCB`, recommendations are selected sequentially. The selected CSV therefore includes dynamic batch-selection columns:

- `Selection_rank`;
- `Acquisition_score`;
- `Selection_diversity`;
- `Selection_redundancy`;
- `Selection_submodular_gain`.

## Add completed wet-lab measurements

```bash
python run_muse.py update \
  --config configs/lkadh_muse.yaml \
  --training data/LKADH/initial_experiments.csv \
  --results data/LKADH/round1_experimental_results.csv \
  --output data/LKADH/training_through_round1.csv
```

Only labels present in the supplied cumulative training file are available to the next round.

## Four round-specific LKADH candidate pools

The default LKADH configuration now loads four explicit candidate pools from:

```text
data/LKADH/candidate_pools/
```

| Round | Candidate-space policy | Candidate count |
|---:|---|---:|
| 1 | global `????` exploration, restricted to 3–4 mutations from WT | 157,757 |
| 2 | six first-site residue families: `R/E/G/H/I/F???` | 47,644 |
| 3 | enriched templates: `R??S`, `W/Y/T/P??A` | 1,805 |
| 4 | local refinement templates: `R?A?`, `R?C?`, `M?PA`, `D?VQ`, `K?LW`, and four `A?xL` local families | 933 |

Round 4 is deliberately narrower than Round 3 because it represents local motif refinement rather than renewed global expansion. Every pool excludes variants already experimentally measured before that round. The pool files retain candidate-family labels, generation rules and mutation counts. Their SHA-256 fingerprints are stored in `candidate_pool_manifest.json`.

Rebuild and validate the pools with:

```bash
python scripts/build_lkadh_candidate_pools.py
```

The candidate-space engine supports either one template, several templates, or an explicit CSV:

```yaml
rounds:
  3:
    patterns: ["R??S", "W??A", "Y??A", "T??A", "P??A"]
    min_mutations_from_wt: 4
    max_candidate_count: 5000
```

```yaml
rounds:
  3:
    candidate_csv: ../data/LKADH/candidate_pools/round_3_candidate_pool.csv
```

Additional controls include `lock_sites_from_best`, `top_parent_count`, `include_residues_from_top_parents`, `excluded_variants`, mutation-count limits and a per-round candidate-count ceiling.

## Structural proximity in Phi

Edit a configuration file:

```yaml
structural_distances_angstrom: [d96, d145, d153, d190]
strict_structural_proximity: true
```

When distances are `null`, equal site weights are used with a warning. This is suitable for software testing, not for claiming exact structural reproduction.

## MUSE internal ablations

```text
full
no_encoder
no_delta
no_mask
no_attention_pooling
no_pairwise
simplified
```

These apply only when `surrogate=MUSE`.

## Reproducibility scope

The repository fixes the four LKADH round-specific candidate spaces, cumulative label timing, model configuration and selection workflow. Exact numerical replay of every historical score additionally depends on experiment-specific structural-distance and training artifacts used in the original campaign.


## Model naming

The manuscript-defined primary model is exposed everywhere as `MUSE`. The implementation uses an attention-based encoder internally, while configurations, command-line options, manifests, result folders and documentation consistently report the model name as MUSE.

## Repository release status

This distribution is prepared for a GitHub source repository. Before making it public, complete `RELEASE_CHECKLIST.md` and verify the copyright holder in `LICENSE`.


## Validate a clean checkout

```bash
python -m pip install -e ".[dev]"
pytest -q
python run_muse.py --help
```

## Citation

GitHub will detect `CITATION.cff` and display a **Cite this repository** option. Update the citation with the final article DOI after publication.

## License

The code is distributed under the MIT License. Confirm the named copyright holder and institutional release requirements before public publication.
