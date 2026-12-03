"""Load Kim Vocal 2 (Mel-Band RoFormer) and unwa BS-RoFormer Leap Xe in PyTorch with the PyPI bs-roformer package.

Kim: the HF checkpoint KimberleyJSN/melbandroformer (hf_hub_download). Leap Xe: set LEAPXE_DIR to the directory
with bs_leap_xe_voc.ckpt and leap_xe_config_voc.yaml (see scripts/convert-leapxe.py for the pinned URLs).
"""
import hashlib, os
from pathlib import Path
import yaml, torch
from bs_roformer import BSRoformer, MelBandRoformer


class TupleSafeLoader(yaml.SafeLoader):
    pass


TupleSafeLoader.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n)))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


KIM_SHA = '87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e'
LEAP_XE_SHA = 'b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d'
# MSST-only constructor options; the Leap Xe config uses their defaults.
MSST_DEFAULTS = {'mlp_expansion_factor': 4, 'skip_connection': False, 'linear_transformer_depth': 0}


def load(name, device='cpu'):
    if name == 'kim':
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download('KimberleyJSN/melbandroformer', 'MelBandRoformer.ckpt',
                               revision='ac9b0614ab3cd7f77219e18ba494dfd93956c348')
        assert sha256(ckpt) == KIM_SHA
        m = MelBandRoformer(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
                            num_bands=60, dim_head=64, heads=8, attn_dropout=0, ff_dropout=0, flash_attn=True,
                            dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
                            stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2)
        chunk = 352800
    elif name == 'leapxe':
        src = Path(os.environ['LEAPXE_DIR'])
        ckpt = src / 'bs_leap_xe_voc.ckpt'
        assert sha256(ckpt) == LEAP_XE_SHA
        cfg = yaml.load(open(src / 'leap_xe_config_voc.yaml'), Loader=TupleSafeLoader)['model']
        for k, v in MSST_DEFAULTS.items():
            assert cfg.pop(k, v) == v, k
        for k in [k for k in cfg if k.startswith('multi_stft') or k == 'use_torch_checkpoint']:
            cfg.pop(k)
        m = BSRoformer(**cfg)
        chunk = 881559
    else:
        raise ValueError(name)
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    sd = sd.get('state_dict', sd)
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device), chunk
