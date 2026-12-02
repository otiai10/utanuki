"""Convert unwa's BS-RoFormer Leap Xe (vocals) checkpoint into YAVI's spectrum-to-spectrum ONNX graph.

Development-time only: YAVI itself runs no Python. The Leap Xe weights state no license, so YAVI does
not download or redistribute them, and the converted graph must stay on your machine.

Download (pinned revision) into one directory:
  https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/Xe/bs_leap_xe_voc.ckpt
  https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/Xe/leap_xe_config_voc.yaml

Environment (tested): Python 3.12, torch 2.15.0, bs-roformer 0.3.10, onnx, onnxruntime 1.32.0, pyyaml, einops.
  python scripts/convert-leapxe.py DOWNLOAD_DIR models/leapxe-vocals.onnx

Graph: input mix_spec [1, 4, 1025, 1722] (L re, L im, R re, R im) of a centered STFT (n_fft 2048, hop 512,
periodic Hann) over an 881559-sample chunk; output stems_spec in the same layout. YAVI does STFT/iSTFT in Rust.
Rewrites, all numerically equivalent to MSST inference:
- the DC bin of the output is zeroed (MSST zero_dc);
- RMSNorm uses x / sqrt(sum(x^2)) instead of F.normalize, so the graph has no ReduceL2 (Core ML);
- time attention runs in batch groups so the [batch, heads, T, T] score tensor stays small.
The script prints the SHA-256 of the result; it must match `LEAPXE_SHA` in src/model.rs.
"""
import argparse, hashlib, math, sys
from pathlib import Path
import numpy as np, torch, yaml
from einops import rearrange, pack, unpack
from bs_roformer import BSRoformer
import bs_roformer.bs_roformer as bsr
import bs_roformer.attend as att

CKPT_SHA = 'b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d'
CONFIG_SHA = 'd3cb8c84be2e9bcbc64c1086e2256dc097ab5addebc5ce507818e90ff8cbdc25'
CHUNK, HOP, FFT = 881559, 512, 2048
# MSST-only constructor options; the Leap Xe config uses their defaults.
MSST_DEFAULTS = {'mlp_expansion_factor': 4, 'skip_connection': False, 'linear_transformer_depth': 0}


class TupleSafeLoader(yaml.SafeLoader):
    pass


TupleSafeLoader.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(src):
    ckpt, config = src / 'bs_leap_xe_voc.ckpt', src / 'leap_xe_config_voc.yaml'
    assert sha256(ckpt) == CKPT_SHA, f'{ckpt}: unexpected SHA-256'
    assert sha256(config) == CONFIG_SHA, f'{config}: unexpected SHA-256'
    cfg = yaml.load(open(config), Loader=TupleSafeLoader)['model']
    for k, v in MSST_DEFAULTS.items():
        assert cfg.pop(k, v) == v, k
    for k in [k for k in cfg if k.startswith('multi_stft') or k == 'use_torch_checkpoint']:
        cfg.pop(k)
    m = BSRoformer(**cfg)
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    m.load_state_dict(sd.get('state_dict', sd), strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def rmsnorm_forward(self, x):
    n = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True)).clamp_min(1e-12)
    return x / n * self.scale * self.gamma


def grouped_attend(groups):
    orig = att.Attend.forward

    def forward(self, q, k, v):
        b = q.shape[0]
        # Only the time transformer (62 bands x 1722 frames) needs it; frequency attention is 62 long.
        if b <= groups or q.shape[-2] <= 256:
            return orig(self, q, k, v)
        size = math.ceil(b / groups)
        return torch.cat([orig(self, q[i:i + size], k[i:i + size], v[i:i + size]) for i in range(0, b, size)], 0)
    return forward


class SpecCore(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, spec):
        m = self.m
        _, _, f, t = spec.shape
        # [1,4,F,T] -> 'b (f s) t c' with stereo interleaved per frequency (index f*2+s)
        lr = torch.stack([torch.stack([spec[:, 0], spec[:, 1]], -1), torch.stack([spec[:, 2], spec[:, 3]], -1)], dim=2)
        stft_repr = lr.reshape(1, f * 2, t, 2)
        x = rearrange(stft_repr, 'b f t c -> b t (f c)')
        x = m.band_split(x)
        for time_transformer, freq_transformer in m.layers:
            x = rearrange(x, 'b t f d -> b f t d')
            x, ps = pack([x], '* t d')
            x = time_transformer(x)
            x, = unpack(x, ps, '* t d')
            x = rearrange(x, 'b f t d -> b t f d')
            x, ps = pack([x], '* f d')
            x = freq_transformer(x)
            x, = unpack(x, ps, '* f d')
        x = m.final_norm(x)
        assert len(m.mask_estimators) == 1
        mask = rearrange(m.mask_estimators[0](x), 'b t (f c) -> b f t c', c=2)
        sr, si = stft_repr[..., 0], stft_repr[..., 1]
        mr, mi = mask[..., 0], mask[..., 1]
        out = torch.stack([sr * mr - si * mi, sr * mi + si * mr], -1).reshape(1, f, 2, t, 2)
        keep = torch.ones(1, f, 1, 1, 1, dtype=out.dtype)
        keep[:, 0] = 0
        out = out * keep
        return torch.stack([out[:, :, 0, :, 0], out[:, :, 0, :, 1], out[:, :, 1, :, 0], out[:, :, 1, :, 1]], dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', type=Path, help='directory with the checkpoint and config')
    p.add_argument('out', type=Path)
    p.add_argument('--groups', type=int, default=31)
    a = p.parse_args()
    assert not a.out.exists(), f'{a.out} exists'
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    model = load(a.src)
    bsr.RMSNorm.forward = rmsnorm_forward
    att.Attend.forward = grouped_attend(a.groups)
    core = SpecCore(model).eval()
    x = torch.randn(1, 4, FFT // 2 + 1, CHUNK // HOP + 1) * 3
    ref = core(x).numpy()
    tmp = a.out.with_suffix('.partial.onnx')
    torch.onnx.export(core, (x,), str(tmp), input_names=['mix_spec'], output_names=['stems_spec'],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    import onnxruntime as ort
    s = ort.InferenceSession(str(tmp), providers=['CPUExecutionProvider'])
    y = s.run(None, {'mix_spec': x.numpy()})[0]
    e = y - ref
    snr = 10 * np.log10((ref ** 2).mean() / (e ** 2).mean())
    print(f'ONNX Runtime vs PyTorch: max abs {np.abs(e).max():.3e}, SNR {snr:.1f} dB')
    if snr < 80:
        sys.exit('converted graph does not match PyTorch; not saving')
    tmp.rename(a.out)
    print(f'saved {a.out}\nsha256 {sha256(a.out)}')


if __name__ == '__main__':
    main()
