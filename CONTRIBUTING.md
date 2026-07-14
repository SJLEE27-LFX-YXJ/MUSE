# Contributing to MUSE

Contributions should preserve the distinction between the manuscript-matched configuration (`surrogate=MUSE`, `acquisition=MUSE`) and optional comparison methods.

## Development setup

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## Pull requests

1. Keep changes focused and document any change to model inputs, calibration, candidate availability, or acquisition scoring.
2. Add tests for new behavior.
3. Do not commit private experimental records, credentials, large checkpoints, or unpublished structures without explicit authorization.
4. State whether a change affects the manuscript-matched MUSE workflow or only an optional baseline.
5. Preserve label timing: current- or later-round experimental outcomes must not enter model fitting or ranking before they are available.

## Data contributions

Use anonymized or publishable data only. Each added dataset should include a README describing provenance, assay units, missing-value handling, variant notation, and the permitted reuse terms.
