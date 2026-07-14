from muse.config import load_config
from muse.model import MUSECoreModel, encode_variants


def test_model_forward_shapes():
    config = load_config('configs/demo_quick.yaml')
    variants = ['SELY', 'RELF', 'MEWY']
    residue_ids, delta, mask = encode_variants(variants, config)
    for ablation in ['full', 'no_encoder', 'no_delta', 'no_mask', 'no_attention_pooling', 'no_pairwise', 'simplified']:
        model = MUSECoreModel(config, ablation=ablation)
        output = model(residue_ids, delta, mask)
        assert tuple(output.shape) == (3,)
