from muse.candidate_space import build_candidate_space
from muse.config import load_config
from muse.data import load_experiments


def test_tested_variants_are_excluded():
    config = load_config('configs/demo_quick.yaml')
    training = load_experiments('data/demo/training.csv', config)
    candidates = build_candidate_space(training, config, 1)
    assert set(training['Variant']).isdisjoint(set(candidates['Variant']))
    assert len(candidates) > 0
