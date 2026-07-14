from muse.config import load_config
from muse.descriptors import residue_change_score, physicochemical_guidance


def test_wt_has_zero_phi():
    config = load_config('configs/demo_quick.yaml')
    result = physicochemical_guidance(config.wild_type, config)
    assert result.phi_raw == 0.0


def test_mutation_has_nonnegative_score():
    assert residue_change_score('S', 'R') > 0
    assert residue_change_score('S', 'S') == 0
