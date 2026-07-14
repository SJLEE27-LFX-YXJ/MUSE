# MACEV5 to MUSE conversion and flexible extension

## Manuscript-matched MUSE core

- Renamed the executable framework and environment to `MUSE`/`muse`.
- Retained the manuscript-primary five-member MUSE ensemble.
- Added WT-referenced mutation-delta and mutation-mask branches, attention pooling and pairwise interaction summary.
- Implemented the fixed manuscript acquisition:
  `0.50*mu_norm + 0.30*sigma_cal_norm + 0.20*Phi_norm`.
- Added mutation-level physicochemical guidance `Phi`, structural-proximity weighting and site-level audit columns.
- Implemented OOB/internal-validation uncertainty calibration.
- Added explicit handling of `n.d.` labels, duplicate variants and label timing.
- Removed hard-coded filename-to-motif inference.
- Added auditable round-specific candidate rules and explicit candidate CSV support.
- Added complete CSV rankings, model artifacts, snapshots and run manifests.
- Added the six MUSE internal ablations described in the SI.

## Version 2 flexibility

- Restored optional `GP`, `DKL`, `DNN ensemble`, `random forest` and `boosting ensemble` surrogates.
- Restored `CALIBRATED_QD`, `GREEDY`, `UCB`, `DIVERSITY_UCB`, `THOMPSON_SAMPLING` and `RANDOM` acquisition choices.
- Kept the MUSE model and MUSE acquisition as the default, so alternative choices are explicit protocol variants rather than silent changes to the manuscript method.
- Implemented sequential diversity/redundancy-aware batch selection for `CALIBRATED_QD` and `DIVERSITY_UCB`.
- Added command-line overrides for surrogate and acquisition choices.
- Added `configs/lkadh_flexible.yaml` documenting all switches.
- Added GP and DKL smoke tests and end-to-end multi-method validation.


## Version 2.1 model naming

- Standardized the manuscript-primary surrogate identifier as `MUSE`.
- Renamed the public core class to `MUSECoreModel` and model artifacts to `MUSE_member_*.pt`.
- Updated configurations, CLI choices, manifests, comparison scripts and documentation to report the model as MUSE.

## 2.2.0 GitHub-ready distribution

- Added manuscript-reported LKADH campaign tables and cumulative training snapshots.
- Added GitHub Actions tests, issue templates, contribution guidance, citation metadata, release checklist, and repository hygiene files.
- Removed generated caches and standardized package version metadata.

## MUSE 2.3.0

- Added four explicit LKADH round-specific candidate pools.
- Added multi-template candidate-space construction through `patterns`.
- Added candidate-family and generation-rule metadata to candidate snapshots.
- Added per-round candidate-count guards.
- Added deterministic candidate-pool reconstruction and SHA-256 manifests.
- Added tests verifying pool separation, label timing and coverage of all four campaign batches.

## MUSE 2.3.1

- Tightened the Round 4 candidate pool from 8,393 to 933 variants so the final refinement stage is narrower than Round 3.
- Replaced the broad `R???` and `A??L` templates with local motif families while retaining all 20 Round 4 campaign candidates.
- Updated candidate-pool checksums, tests, documentation and release metadata.
