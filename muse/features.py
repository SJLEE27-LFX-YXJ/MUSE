from __future__ import annotations

import numpy as np

from .config import CANONICAL_AAS, MUSEConfig
from .descriptors import residue_change_score

AA_TO_INDEX = {aa: i for i, aa in enumerate(CANONICAL_AAS)}


def one_hot_features(variants: list[str], config: MUSEConfig) -> np.ndarray:
    """Return the portable mutation encoding used by alternative non-MUSE surrogates.

    The representation contains residue one-hot vectors, WT-referenced delta vectors,
    mutation masks and one mutation-level physicochemical score per engineered site.
    """
    n = len(variants)
    n_sites = len(config.positions)
    one_hot = np.zeros((n, n_sites, 20), dtype=np.float32)
    wt_one_hot = np.zeros((n_sites, 20), dtype=np.float32)
    for site, aa in enumerate(config.wild_type):
        wt_one_hot[site, AA_TO_INDEX[aa]] = 1.0
    mask = np.zeros((n, n_sites), dtype=np.float32)
    descriptor = np.zeros((n, n_sites), dtype=np.float32)
    for row, variant in enumerate(variants):
        for site, aa in enumerate(variant):
            one_hot[row, site, AA_TO_INDEX[aa]] = 1.0
            mask[row, site] = float(aa != config.wild_type[site])
            descriptor[row, site] = residue_change_score(config.wild_type[site], aa)
    delta = one_hot - wt_one_hot[None, :, :]
    return np.concatenate(
        [
            one_hot.reshape(n, -1),
            delta.reshape(n, -1),
            mask,
            descriptor,
        ],
        axis=1,
    )


def diversity_features(variants: list[str], config: MUSEConfig) -> np.ndarray:
    """Compact one-hot features for diversity calculations."""
    n = len(variants)
    n_sites = len(config.positions)
    result = np.zeros((n, n_sites * 20), dtype=np.float32)
    for row, variant in enumerate(variants):
        for site, aa in enumerate(variant):
            result[row, site * 20 + AA_TO_INDEX[aa]] = 1.0
    return result
