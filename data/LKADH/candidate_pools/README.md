# LKADH round-specific candidate pools

The four CSV files in this directory are the candidate spaces used by the default LKADH configuration.
Each pool is fixed before model fitting for its round and excludes variants already measured before that round.

| Round | Phase | Templates | Candidates |
|---:|---|---|---:|
| 1 | global exploration | `????`, 3–4 mutations from WT | 157,757 |
| 2 | residue-family accumulation | `R???`, `E???`, `G???`, `H???`, `I???`, `F???` | 47,644 |
| 3 | enriched-family exploitation | `R??S`, `W??A`, `Y??A`, `T??A`, `P??A` | 1,805 |
| 4 | local family refinement | `R?A?`, `R?C?`, `M?PA`, `D?VQ`, `K?LW`, `A?GL`, `A?IL`, `A?FL`, `A?YL` | 933 |

Round 4 is deliberately narrower than Round 3 because it represents local motif refinement rather than renewed global expansion.

Each CSV contains:

- `Pool_index`;
- `Variant`;
- `Candidate_family`;
- `Generation_rule`;
- `Mutation_count`.

Rebuild and verify all four files with:

```bash
python scripts/build_lkadh_candidate_pools.py
```

The generator validates that all 20 campaign candidates from each round are members of the corresponding pool and writes SHA-256 fingerprints to `candidate_pool_manifest.json`.
