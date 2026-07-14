# Public release checklist

- [ ] Confirm repository name, visibility, and owner account or organization.
- [ ] Confirm all co-authors and institutions approve public release.
- [ ] Confirm the MIT license and copyright holder are correct.
- [ ] Confirm no journal embargo or data-release restriction applies.
- [ ] Replace any manuscript-only wording after publication and add the DOI.
- [ ] Verify `CITATION.cff` author order and software version.
- [ ] Run `python -m pip install -e ".[dev]"` and `pytest -q` from a clean clone.
- [ ] Run the quick demo and inspect generated outputs.
- [ ] Confirm no credentials, private data, checkpoints, or temporary files are tracked.
- [ ] Create a tagged release, such as `v2.3.1`, after the initial commit is verified.
