# Validation report

Validation performed in the supplied execution environment:

- all Python modules compiled successfully;
- 9 unit tests passed;
- the four explicit LKADH round-specific candidate pools contain 157,757, 47,644, 1,805 and 933 untested variants, respectively;
- every set of 20 round-specific campaign candidates is contained in its corresponding candidate pool;
- no candidate pool contains a variant already present in the cumulative training data available before that round;
- all candidate-pool files are checksum-tracked in `candidate_pool_manifest.json`;
- GP + MUSE completed a full quick recommendation workflow;
- DKL + CALIBRATED_QD completed a full quick recommendation workflow with sequential batch selection;
- MUSE model + UCB completed a full quick recommendation workflow;
- each workflow exported rankings, recommendations, candidate snapshots, model artifacts and a run manifest;
- the LKADH initial dataset contains 60 records, 59 usable `ee` labels and a measured-label mean of 20.9661%.

Scikit-learn may emit Gaussian-process kernel convergence warnings on very small demonstration datasets. These warnings indicate that a fitted kernel parameter reached a bound; they do not represent a failed run.
