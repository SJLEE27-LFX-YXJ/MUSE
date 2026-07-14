from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np

from .config import CANONICAL_AAS, MUSEConfig

# Common residue-property scales used only to encode changes between WT and mutant residues.
# Continuous differences are divided by the across-amino-acid range, as specified by MUSE.
AA_PROPERTIES: dict[str, dict[str, float | str]] = {
    "A": {"volume": 88.6,  "hydrophobicity": 1.8,  "polarity": 8.1,  "charge": "neutral",  "aromatic": "no",  "hbond": "none"},
    "C": {"volume": 108.5, "hydrophobicity": 2.5,  "polarity": 5.5,  "charge": "neutral",  "aromatic": "no",  "hbond": "both"},
    "D": {"volume": 111.1, "hydrophobicity": -3.5, "polarity": 13.0, "charge": "negative", "aromatic": "no",  "hbond": "acceptor"},
    "E": {"volume": 138.4, "hydrophobicity": -3.5, "polarity": 12.3, "charge": "negative", "aromatic": "no",  "hbond": "acceptor"},
    "F": {"volume": 189.9, "hydrophobicity": 2.8,  "polarity": 5.2,  "charge": "neutral",  "aromatic": "yes", "hbond": "none"},
    "G": {"volume": 60.1,  "hydrophobicity": -0.4, "polarity": 9.0,  "charge": "neutral",  "aromatic": "no",  "hbond": "none"},
    "H": {"volume": 153.2, "hydrophobicity": -3.2, "polarity": 10.4, "charge": "positive", "aromatic": "yes", "hbond": "both"},
    "I": {"volume": 166.7, "hydrophobicity": 4.5,  "polarity": 5.2,  "charge": "neutral",  "aromatic": "no",  "hbond": "none"},
    "K": {"volume": 168.6, "hydrophobicity": -3.9, "polarity": 11.3, "charge": "positive", "aromatic": "no",  "hbond": "donor"},
    "L": {"volume": 166.7, "hydrophobicity": 3.8,  "polarity": 4.9,  "charge": "neutral",  "aromatic": "no",  "hbond": "none"},
    "M": {"volume": 162.9, "hydrophobicity": 1.9,  "polarity": 5.7,  "charge": "neutral",  "aromatic": "no",  "hbond": "acceptor"},
    "N": {"volume": 114.1, "hydrophobicity": -3.5, "polarity": 11.6, "charge": "neutral",  "aromatic": "no",  "hbond": "both"},
    "P": {"volume": 112.7, "hydrophobicity": -1.6, "polarity": 8.0,  "charge": "neutral",  "aromatic": "no",  "hbond": "none"},
    "Q": {"volume": 143.8, "hydrophobicity": -3.5, "polarity": 10.5, "charge": "neutral",  "aromatic": "no",  "hbond": "both"},
    "R": {"volume": 173.4, "hydrophobicity": -4.5, "polarity": 10.5, "charge": "positive", "aromatic": "no",  "hbond": "donor"},
    "S": {"volume": 89.0,  "hydrophobicity": -0.8, "polarity": 9.2,  "charge": "neutral",  "aromatic": "no",  "hbond": "both"},
    "T": {"volume": 116.1, "hydrophobicity": -0.7, "polarity": 8.6,  "charge": "neutral",  "aromatic": "no",  "hbond": "both"},
    "V": {"volume": 140.0, "hydrophobicity": 4.2,  "polarity": 5.9,  "charge": "neutral",  "aromatic": "no",  "hbond": "none"},
    "W": {"volume": 227.8, "hydrophobicity": -0.9, "polarity": 5.4,  "charge": "neutral",  "aromatic": "yes", "hbond": "donor"},
    "Y": {"volume": 193.6, "hydrophobicity": -1.3, "polarity": 6.2,  "charge": "neutral",  "aromatic": "yes", "hbond": "both"},
}

_CONTINUOUS = ("volume", "hydrophobicity", "polarity")
_CATEGORICAL = ("charge", "aromatic", "hbond")
_RANGES = {
    name: max(float(AA_PROPERTIES[aa][name]) for aa in CANONICAL_AAS)
    - min(float(AA_PROPERTIES[aa][name]) for aa in CANONICAL_AAS)
    for name in _CONTINUOUS
}


@dataclass(frozen=True)
class PhiBreakdown:
    phi_raw: float
    site_scores: tuple[float, ...]
    proximity_weights: tuple[float, ...]
    mutation_mask: tuple[int, ...]


def residue_change_score(wt: str, mutant: str) -> float:
    if wt == mutant:
        return 0.0
    changes: list[float] = []
    for name in _CONTINUOUS:
        diff = abs(float(AA_PROPERTIES[mutant][name]) - float(AA_PROPERTIES[wt][name]))
        changes.append(diff / (_RANGES[name] + 1e-12))
    for name in _CATEGORICAL:
        changes.append(float(AA_PROPERTIES[mutant][name] != AA_PROPERTIES[wt][name]))
    return float(np.mean(changes))


def structural_proximity_weights(config: MUSEConfig) -> np.ndarray:
    n_sites = len(config.positions)
    distances = config.structural_distances_angstrom
    if distances is None:
        warnings.warn(
            "No structural distances were supplied; Φ uses uniform site weights. "
            "Provide docking-derived Cβ/Cα-to-substrate-centroid distances for article-matched use.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.full(n_sites, 1.0 / n_sites, dtype=float)
    raw = 1.0 / (np.asarray(distances, dtype=float) + 1.0)
    return raw / raw.sum()


def physicochemical_guidance(
    variant: str,
    config: MUSEConfig,
    proximity_weights: np.ndarray | None = None,
) -> PhiBreakdown:
    weights = structural_proximity_weights(config) if proximity_weights is None else proximity_weights
    site_scores = np.asarray(
        [residue_change_score(wt, aa) for wt, aa in zip(config.wild_type, variant)],
        dtype=float,
    )
    mutation_mask = np.asarray(
        [int(wt != aa) for wt, aa in zip(config.wild_type, variant)], dtype=float
    )
    denominator = float(np.sum(mutation_mask * weights))
    if denominator <= 0:
        phi = 0.0
    else:
        phi = float(np.sum(mutation_mask * weights * site_scores) / (denominator + 1e-8))
    return PhiBreakdown(
        phi_raw=phi,
        site_scores=tuple(float(x) for x in site_scores),
        proximity_weights=tuple(float(x) for x in weights),
        mutation_mask=tuple(int(x) for x in mutation_mask),
    )
