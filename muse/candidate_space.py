from __future__ import annotations

from collections import OrderedDict
from itertools import product
from pathlib import Path
import pandas as pd

from .config import MUSEConfig, CandidateRule
from .data import _validate_variant


def hamming_distance(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("Hamming distance requires strings of equal length.")
    return sum(x != y for x, y in zip(a, b))


def _best_observed_variant(training: pd.DataFrame, config: MUSEConfig) -> str:
    ycol = config.data.objective_column
    vcol = config.data.variant_column
    labelled = training.loc[training[ycol].notna()]
    if labelled.empty:
        raise ValueError("Cannot lock sites from the best variant because no labels are available.")
    return str(labelled.sort_values(ycol, ascending=False).iloc[0][vcol])


def _effective_alphabets(
    training: pd.DataFrame,
    config: MUSEConfig,
    rule: CandidateRule,
) -> list[list[str]]:
    alphabets = [list(x) for x in config.allowed_residues]
    if rule.include_residues_from_top_parents and rule.top_parent_count > 0:
        ycol = config.data.objective_column
        vcol = config.data.variant_column
        labelled = training.loc[training[ycol].notna()].sort_values(ycol, ascending=False)
        parents = labelled.head(rule.top_parent_count)[vcol].astype(str).tolist()
        for site in range(len(alphabets)):
            observed = {variant[site] for variant in parents}
            alphabets[site] = [
                aa for aa in alphabets[site]
                if aa in observed or aa == config.wild_type[site]
            ]
    return alphabets


def _resolved_patterns(
    training: pd.DataFrame,
    config: MUSEConfig,
    rule: CandidateRule,
) -> list[str]:
    patterns = list(rule.patterns)
    if rule.pattern is not None:
        patterns.insert(0, rule.pattern)
    if not patterns:
        patterns = ["?" * len(config.positions)]

    best = _best_observed_variant(training, config) if rule.lock_sites_from_best else None
    resolved: list[str] = []
    for pattern in patterns:
        chars = list(pattern)
        if best is not None:
            for site in rule.lock_sites_from_best:
                chars[site] = best[site]
        resolved.append("".join(chars))
    return resolved


def _generate_from_patterns(
    training: pd.DataFrame,
    config: MUSEConfig,
    rule: CandidateRule,
    round_id: int,
) -> pd.DataFrame:
    alphabets = _effective_alphabets(training, config, rule)
    patterns = _resolved_patterns(training, config, rule)

    # Ordered mapping preserves deterministic family and variant order. A variant
    # matching multiple templates records all matching families.
    families_by_variant: OrderedDict[str, list[str]] = OrderedDict()
    projected = 0
    for pattern in patterns:
        choices: list[list[str]] = []
        for site, token in enumerate(pattern):
            if token == "?":
                choices.append(alphabets[site])
            else:
                if token not in alphabets[site]:
                    raise ValueError(
                        f"Round {round_id} fixes residue {token} at site {config.positions[site]}, "
                        "but it is outside the configured allowed residues."
                    )
                choices.append([token])
        family_size = 1
        for choice in choices:
            family_size *= len(choice)
        projected += family_size
        if rule.max_candidate_count is not None and projected > rule.max_candidate_count * 4:
            raise ValueError(
                f"Round {round_id} templates project to more than "
                f"{rule.max_candidate_count * 4:,} raw combinations. Tighten the templates or "
                "increase max_candidate_count deliberately."
            )
        family_name = f"pattern:{pattern}"
        for items in product(*choices):
            variant = "".join(items)
            families = families_by_variant.setdefault(variant, [])
            if family_name not in families:
                families.append(family_name)

    frame = pd.DataFrame(
        {
            config.data.variant_column: list(families_by_variant.keys()),
            "Candidate_family": ["|".join(x) for x in families_by_variant.values()],
            "Generation_rule": [rule.pool_name or f"round_{round_id}_templates"]
            * len(families_by_variant),
        }
    )
    return frame


def _load_candidate_csv(path: Path, config: MUSEConfig, round_id: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    vcol = config.data.variant_column
    if vcol not in frame.columns:
        aliases = [c for c in ("Variant", "Combo", "variant", "combo") if c in frame.columns]
        if len(aliases) != 1:
            raise ValueError(f"Candidate file {path} must contain {vcol!r}.")
        frame = frame.rename(columns={aliases[0]: vcol})
    frame = frame.copy()
    frame[vcol] = [_validate_variant(x, config) for x in frame[vcol].tolist()]
    if "Candidate_family" not in frame.columns:
        frame["Candidate_family"] = f"csv:round_{round_id}"
    if "Generation_rule" not in frame.columns:
        frame["Generation_rule"] = path.name
    return frame


def build_candidate_space(
    training: pd.DataFrame,
    config: MUSEConfig,
    round_id: int,
) -> pd.DataFrame:
    rule = config.rounds.get(
        round_id,
        CandidateRule(pattern="?" * len(config.positions), pool_name=f"round_{round_id}_default"),
    )
    vcol = config.data.variant_column

    if rule.candidate_csv:
        frame = _load_candidate_csv(Path(rule.candidate_csv), config, round_id)
    else:
        frame = _generate_from_patterns(training, config, rule, round_id)

    tested = set(training[vcol].astype(str))
    excluded = set(rule.excluded_variants)
    kept_rows: list[dict] = []
    seen: set[str] = set()
    for record in frame.to_dict(orient="records"):
        variant = str(record[vcol])
        if variant in tested or variant in excluded or variant in seen:
            continue
        mutations = hamming_distance(variant, config.wild_type)
        if rule.max_mutations_from_wt is not None and mutations > rule.max_mutations_from_wt:
            continue
        if rule.min_mutations_from_wt is not None and mutations < rule.min_mutations_from_wt:
            continue
        seen.add(variant)
        record[vcol] = variant
        record["Mutation_count"] = mutations
        kept_rows.append(record)

    if not kept_rows:
        raise ValueError(f"Round {round_id} candidate space is empty after exclusions.")
    if rule.max_candidate_count is not None and len(kept_rows) > rule.max_candidate_count:
        raise ValueError(
            f"Round {round_id} candidate space contains {len(kept_rows):,} variants, exceeding "
            f"max_candidate_count={rule.max_candidate_count:,}."
        )
    return pd.DataFrame(kept_rows).reset_index(drop=True)
