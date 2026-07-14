from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml

CANONICAL_AAS = tuple("ACDEFGHIKLMNPQRSTVWY")

SURROGATE_CHOICES = (
    "MUSE",
    "dnn_ensemble",
    "gp",
    "dkl",
    "random_forest",
    "boosting_ensemble",
)

ACQUISITION_CHOICES = (
    "MUSE",
    "CALIBRATED_QD",
    "GREEDY",
    "UCB",
    "DIVERSITY_UCB",
    "THOMPSON_SAMPLING",
    "RANDOM",
)


@dataclass
class ModelConfig:
    # Article-matched default. Other choices are protocol-matched comparators.
    surrogate: str = "MUSE"
    ensemble_size: int = 5
    d_model: int = 32
    n_heads: int = 4
    num_layers: int = 1
    ff_dim: int = 64
    dropout: float = 0.10
    batch_size: int = 16
    max_epochs: int = 500
    patience: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    huber_delta: float = 1.0
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    device: str = "auto"
    inference_batch_size: int = 4096
    cpu_threads: int = 4

    # DNN / DKL settings.
    dnn_hidden_dims: list[int] = field(default_factory=lambda: [64, 32])
    dkl_hidden_dims: list[int] = field(default_factory=lambda: [64, 32])
    dkl_latent_dim: int = 12

    # GP settings. Implemented with scikit-learn for portability.
    gp_kernel: str = "rbf"  # rbf or matern
    gp_alpha: float = 1e-4
    gp_restarts: int = 1
    gp_cv_folds: int = 5

    # Classical ensemble settings.
    random_forest_estimators: int = 300
    boosting_estimators: int = 200


@dataclass
class AcquisitionConfig:
    # The article-defined MUSE acquisition remains the default.
    strategy: str = "MUSE"
    alpha_mean: float = 0.50
    beta_uncertainty: float = 0.30
    gamma_phi: float = 0.20
    epsilon: float = 1e-8
    selected_per_round: int = 20

    # Optional active-learning alternatives retained from MACEV5-style workflows.
    xi: float = 4.0
    diversity_lambda: float = 0.25
    redundancy_lambda: float = 0.15
    thompson_seed: int = 0
    random_seed: int = 0

    # CALIBRATED_QD is kept in its original quality-diversity form by default.
    # Set qd_phi_weight > 0 to add a normalized physicochemical term deliberately.
    qd_phi_weight: float = 0.0


@dataclass
class DataConfig:
    variant_column: str = "Variant"
    objective_column: str = "ee"
    yield_column: str | None = "Yield"
    duplicate_policy: str = "error"  # error, mean, median, first, last
    objective_unit: str = "percent"


@dataclass
class CandidateRule:
    pattern: str | None = None
    patterns: list[str] = field(default_factory=list)
    candidate_csv: str | None = None
    pool_name: str | None = None
    max_candidate_count: int | None = 250000
    max_mutations_from_wt: int | None = None
    min_mutations_from_wt: int | None = None
    lock_sites_from_best: list[int] = field(default_factory=list)
    top_parent_count: int = 0
    include_residues_from_top_parents: bool = False
    excluded_variants: list[str] = field(default_factory=list)


@dataclass
class MUSEConfig:
    project_name: str
    positions: list[int | str]
    wild_type: str
    allowed_residues: list[list[str]]
    structural_distances_angstrom: list[float] | None = None
    strict_structural_proximity: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    rounds: dict[int, CandidateRule] = field(default_factory=dict)

    def validate(self) -> None:
        n_sites = len(self.positions)
        if len(self.wild_type) != n_sites:
            raise ValueError(
                f"wild_type has length {len(self.wild_type)}, but {n_sites} positions were configured."
            )
        if len(self.allowed_residues) != n_sites:
            raise ValueError("allowed_residues must contain one residue list per engineered site.")
        for i, residues in enumerate(self.allowed_residues):
            invalid = sorted(set(residues) - set(CANONICAL_AAS))
            if invalid:
                raise ValueError(f"Invalid residues at site {self.positions[i]}: {invalid}")
            if self.wild_type[i] not in residues:
                raise ValueError(
                    f"Wild-type residue {self.wild_type[i]} is absent from allowed residues at site {self.positions[i]}."
                )
        if self.structural_distances_angstrom is not None:
            if len(self.structural_distances_angstrom) != n_sites:
                raise ValueError("structural_distances_angstrom must have one value per site.")
            if any(d < 0 for d in self.structural_distances_angstrom):
                raise ValueError("Structural distances must be non-negative.")
        elif self.strict_structural_proximity:
            raise ValueError(
                "strict_structural_proximity=true requires structural_distances_angstrom."
            )

        raw_surrogate = str(self.model.surrogate).strip()
        # Public and canonical model name: MUSE.
        if raw_surrogate.lower() == "muse":
            self.model.surrogate = "MUSE"
        else:
            self.model.surrogate = raw_surrogate.lower()
        if self.model.surrogate not in SURROGATE_CHOICES:
            raise ValueError(
                f"Unknown surrogate {self.model.surrogate!r}. Available: {SURROGATE_CHOICES}"
            )
        self.acquisition.strategy = self.acquisition.strategy.upper()
        if self.acquisition.strategy not in ACQUISITION_CHOICES:
            raise ValueError(
                f"Unknown acquisition {self.acquisition.strategy!r}. Available: {ACQUISITION_CHOICES}"
            )

        weights = (
            self.acquisition.alpha_mean
            + self.acquisition.beta_uncertainty
            + self.acquisition.gamma_phi
        )
        if self.acquisition.strategy == "MUSE" and abs(weights - 1.0) > 1e-8:
            raise ValueError(
                f"MUSE acquisition weights must sum to 1.0; received {weights:.6f}."
            )
        if self.acquisition.xi < 0:
            raise ValueError("acquisition.xi must be non-negative.")
        if self.acquisition.diversity_lambda < 0 or self.acquisition.redundancy_lambda < 0:
            raise ValueError("Diversity and redundancy coefficients must be non-negative.")
        if self.acquisition.qd_phi_weight < 0:
            raise ValueError("qd_phi_weight must be non-negative.")

        if self.model.surrogate == "MUSE" and self.model.d_model % self.model.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads for the MUSE model.")
        if self.model.ensemble_size < 1:
            raise ValueError("ensemble_size must be at least 1.")
        if self.model.surrogate in {"MUSE", "dnn_ensemble", "dkl", "boosting_ensemble"} and len(self.model.seeds) < self.model.ensemble_size:
            raise ValueError("The seed list must contain at least ensemble_size entries.")
        if self.model.gp_cv_folds < 2:
            raise ValueError("gp_cv_folds must be at least 2.")
        if self.model.gp_kernel.lower() not in {"rbf", "matern"}:
            raise ValueError("gp_kernel must be 'rbf' or 'matern'.")

        for round_id, rule in self.rounds.items():
            all_patterns = list(rule.patterns)
            if rule.pattern is not None:
                all_patterns.insert(0, rule.pattern)
            for pattern in all_patterns:
                if len(pattern) != n_sites:
                    raise ValueError(f"Round {round_id} pattern {pattern!r} must have length {n_sites}.")
                invalid = sorted(set(pattern) - (set(CANONICAL_AAS) | {"?"}))
                if invalid:
                    raise ValueError(
                        f"Round {round_id} pattern {pattern!r} contains invalid characters: {invalid}"
                    )
            if rule.candidate_csv and all_patterns:
                raise ValueError(
                    f"Round {round_id} must use candidate_csv or pattern templates, not both."
                )
            if rule.max_candidate_count is not None and rule.max_candidate_count < 1:
                raise ValueError(f"Round {round_id} max_candidate_count must be positive.")
            for idx in rule.lock_sites_from_best:
                if not 0 <= idx < n_sites:
                    raise ValueError(f"Round {round_id} lock site index {idx} is out of range.")


def _expand_allowed_residues(raw: Any, n_sites: int) -> list[list[str]]:
    if isinstance(raw, str):
        residues = list(raw)
        return [residues[:] for _ in range(n_sites)]
    if isinstance(raw, list) and raw and all(isinstance(x, str) for x in raw):
        # A single amino-acid list shared by every site.
        if len(raw) == n_sites and all(len(x) == 1 for x in raw):
            raise ValueError(
                "allowed_residues appears to contain one fixed residue per site. "
                "Use a list of lists, or a single 20-residue string."
            )
        return [list(raw) for _ in range(n_sites)]
    if isinstance(raw, list) and len(raw) == n_sites:
        result: list[list[str]] = []
        for item in raw:
            if isinstance(item, str):
                result.append(list(item))
            elif isinstance(item, list):
                result.append([str(x) for x in item])
            else:
                raise TypeError("Each allowed-residues entry must be a string or a list.")
        return result
    raise TypeError("allowed_residues must be a residue string or one residue list per site.")


def load_config(path: str | Path) -> MUSEConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping.")

    positions = raw["positions"]
    n_sites = len(positions)
    model = ModelConfig(**raw.get("model", {}))
    acquisition = AcquisitionConfig(**raw.get("acquisition", {}))
    data = DataConfig(**raw.get("data", {}))

    rounds: dict[int, CandidateRule] = {}
    for key, value in (raw.get("rounds") or {}).items():
        rule = CandidateRule(**(value or {}))
        if rule.candidate_csv:
            candidate_path = Path(rule.candidate_csv)
            if not candidate_path.is_absolute():
                candidate_path = (path.parent / candidate_path).resolve()
            rule.candidate_csv = str(candidate_path)
        rounds[int(key)] = rule

    config = MUSEConfig(
        project_name=str(raw["project_name"]),
        positions=list(positions),
        wild_type=str(raw["wild_type"]).upper(),
        allowed_residues=_expand_allowed_residues(
            raw.get("allowed_residues", "ACDEFGHIKLMNPQRSTVWY"), n_sites
        ),
        structural_distances_angstrom=raw.get("structural_distances_angstrom"),
        strict_structural_proximity=bool(raw.get("strict_structural_proximity", False)),
        model=model,
        acquisition=acquisition,
        data=data,
        rounds=rounds,
    )
    config.validate()
    return config
