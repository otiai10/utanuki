"""Convert unwa's BS-RoFormer Leap Xe (vocals) checkpoint into utanuki's split ONNX graphs.

Development-time only: utanuki itself runs no Python. The Leap Xe weights state no license, so utanuki does
not download or redistribute them, and the converted graphs must stay on your machine.

Download (pinned revision) into one directory:
  https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/Xe/bs_leap_xe_voc.ckpt
  https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/Xe/leap_xe_config_voc.yaml

Environment (tested; the pinned SHA-256 depends on it): Python 3.12.9, torch 2.15.0, bs-roformer 0.3.10,
rotary-embedding-torch 0.9.2, onnx 1.23.2, onnxruntime 1.32.0, einops 0.8.2, pyyaml 6.0.4, numpy 2.5.5.
  python scripts/convert-leapxe.py DOWNLOAD_DIR models/leapxe

Why split: one 20-second chunk through the whole network as a single graph peaked at ~17 GB on CPU and
exhausted memory on Core ML. utanuki instead runs the network piece by piece and feeds each transformer
a fixed batch of rows, so peak memory follows --time-batch / --freq-batch, not the chunk length.
utanuki pins the SHA-256 of the default conversion; other batch sizes are rejected unless the pin is changed.
The rows of a transformer are independent, so batching does not change the result.

Pieces (T = 1722 frames, F = 90 bands, D = 256):
  pre.onnx       mix_spec [1, 4, 1025, T] -> x [T, F, D]          (stereo spectrum -> band embeddings)
  time_NN.onnx   x [time_batch, T, D] -> y                        (layer NN attention over time, per band)
  freq_NN.onnx   x [freq_batch, F, D] -> y                        (layer NN attention over bands, per frame)
  post.onnx      x [T, F, D], mix_spec -> stems_spec [1, 4, 1025, T]
mix_spec / stems_spec use utanuki's layout (L re, L im, R re, R im) of a centered STFT (n_fft 2048, hop 512,
periodic Hann) over an 881559-sample chunk. utanuki does STFT/iSTFT in Rust.
Rewrites, all numerically equivalent to MSST inference:
- the DC bin of the output is zeroed (MSST zero_dc);
- RMSNorm uses x / sqrt(sum(x^2)) instead of F.normalize, so no graph has ReduceL2 (Core ML);
- full-width rotary embedding skips the empty pass-through slices (Core ML rejects zero-size tensors).
manifest.txt lists each file's SHA-256; its own SHA-256 must match `LEAPXE_SHA` in core/src/model.rs.
"""
import argparse, hashlib, math, sys
from pathlib import Path
import numpy as np, onnx, torch, yaml
from einops import rearrange, pack, unpack
from bs_roformer import BSRoformer
import bs_roformer.bs_roformer as bsr
import bs_roformer.attend as att
import rotary_embedding_torch.rotary_embedding_torch as rot

CKPT_SHA = 'b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d'
CONFIG_SHA = 'd3cb8c84be2e9bcbc64c1086e2256dc097ab5addebc5ce507818e90ff8cbdc25'
CHUNK, HOP, FFT = 881559, 512, 2048
FRAMES, BINS = CHUNK // HOP + 1, FFT // 2 + 1
VERSION = 'lxv1'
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


_apply_rotary = rot.apply_rotary_emb


def apply_rotary_full(freqs, t, start_index=0, scale=1., seq_dim=-2, freqs_seq_dim=None, inverse=False):
    if start_index != 0 or t.ndim == 3 or freqs_seq_dim is not None or freqs.shape[-1] != t.shape[-1]:
        return _apply_rotary(freqs, t, start_index, scale, seq_dim, freqs_seq_dim, inverse)
    if inverse:
        freqs = -freqs
    # Same arithmetic as rotary_embedding_torch, without concatenating empty left/right slices.
    return ((t * freqs.cos() * scale) + (rot.rotate_half(t) * freqs.sin() * scale)).type(t.dtype)


def grouped_attend(groups):
    """Only for the PyTorch reference run: keeps the [batch, heads, T, T] scores small."""
    orig = att.Attend.forward

    def forward(self, q, k, v):
        b = q.shape[0]
        if b <= groups or q.shape[-2] <= 256:
            return orig(self, q, k, v)
        size = math.ceil(b / groups)
        return torch.cat([orig(self, q[i:i + size], k[i:i + size], v[i:i + size]) for i in range(0, b, size)], 0)
    return forward


def to_stft_repr(spec):
    """[1,4,F,T] -> [1, F*2, T, 2] with stereo interleaved per frequency (index f*2+s)."""
    _, _, f, t = spec.shape
    lr = torch.stack([torch.stack([spec[:, 0], spec[:, 1]], -1), torch.stack([spec[:, 2], spec[:, 3]], -1)], dim=2)
    return lr.reshape(1, f * 2, t, 2)


class Pre(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, spec):
        x = rearrange(to_stft_repr(spec), 'b f t c -> b t (f c)')
        return self.m.band_split(x)[0]  # [T, F, D]


class Post(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, spec):
        m = self.m
        f, t = spec.shape[2], spec.shape[3]
        stft_repr = to_stft_repr(spec)
        x = m.final_norm(x[None])
        assert len(m.mask_estimators) == 1
        mask = rearrange(m.mask_estimators[0](x), 'b t (f c) -> b f t c', c=2)
        sr, si = stft_repr[..., 0], stft_repr[..., 1]
        mr, mi = mask[..., 0], mask[..., 1]
        out = torch.stack([sr * mr - si * mi, sr * mi + si * mr], -1).reshape(1, f, 2, t, 2)
        keep = torch.ones(1, f, 1, 1, 1, dtype=out.dtype)
        keep[:, 0] = 0
        out = out * keep
        return torch.stack([out[:, :, 0, :, 0], out[:, :, 0, :, 1], out[:, :, 1, :, 0], out[:, :, 1, :, 1]], dim=1)


def whole(m, spec):
    """The unsplit network (same as MSST's BSRoformer.forward between STFT and iSTFT)."""
    x = Pre(m)(spec)[None]
    for time_transformer, freq_transformer in m.layers:
        x = rearrange(x, 'b t f d -> b f t d')
        x, ps = pack([x], '* t d')
        x = time_transformer(x)
        x, = unpack(x, ps, '* t d')
        x = rearrange(x, 'b f t d -> b t f d')
        x, ps = pack([x], '* f d')
        x = freq_transformer(x)
        x, = unpack(x, ps, '* f d')
    return Post(m)(x[0], spec)


def export(module, args, names, outputs, path, key):
    torch.onnx.export(module, args, str(path), input_names=names, output_names=outputs,
                      opset_version=17, dynamo=False, do_constant_folding=True)
    model = onnx.load(str(path))
    entry = model.metadata_props.add()
    entry.key, entry.value = 'COREML_CACHE_KEY', key  # compiled-model cache key for ONNX Runtime's Core ML EP
    onnx.save(model, str(path))
    assert not any(n.op_type == 'ReduceL2' for n in model.graph.node), path


def batched(session, x, batch):
    """Run rows of x through a fixed-batch graph, zero-padding the last batch (what utanuki does)."""
    out = np.empty_like(x)
    for i in range(0, len(x), batch):
        part = x[i:i + batch]
        n = len(part)
        if n < batch:
            part = np.concatenate([part, np.zeros((batch - n,) + part.shape[1:], part.dtype)])
        out[i:i + n] = session.run(None, {'x': part})[0][:n]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', type=Path, help='directory with the checkpoint and config')
    p.add_argument('out', type=Path, help='new directory for the graphs')
    p.add_argument('--time-batch', type=int, default=6, help='bands per time-attention run (memory ~ batch)')
    p.add_argument('--freq-batch', type=int, default=287, help='frames per band-attention run')
    a = p.parse_args()
    assert not a.out.exists(), f'{a.out} exists'
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    m = load(a.src)
    bsr.RMSNorm.forward = rmsnorm_forward
    rot.apply_rotary_emb = apply_rotary_full
    tmp = a.out.with_name(a.out.name + '.partial')
    tmp.mkdir(parents=True)
    spec = torch.randn(1, 4, BINS, FRAMES) * 3
    x = Pre(m)(spec)
    _, bands, dim = x.shape
    export(Pre(m), (spec,), ['mix_spec'], ['x'], tmp / 'pre.onnx', f'{VERSION}pre')
    names = ['pre.onnx']
    for i, (time_t, freq_t) in enumerate(m.layers):
        export(time_t, (torch.randn(a.time_batch, FRAMES, dim),), ['x'], ['y'], tmp / f'time_{i:02}.onnx', f'{VERSION}time{i:02}b{a.time_batch}')
        export(freq_t, (torch.randn(a.freq_batch, bands, dim),), ['x'], ['y'], tmp / f'freq_{i:02}.onnx', f'{VERSION}freq{i:02}b{a.freq_batch}')
        names += [f'time_{i:02}.onnx', f'freq_{i:02}.onnx']
        print(f'exported layer {i}', flush=True)
    export(Post(m), (x, spec), ['x', 'mix_spec'], ['stems_spec'], tmp / 'post.onnx', f'{VERSION}post')
    names.append('post.onnx')

    # Check: the pieces in ONNX Runtime, batched as utanuki runs them, against the unsplit network in PyTorch.
    import onnxruntime as ort
    run = lambda name: ort.InferenceSession(str(tmp / name), providers=['CPUExecutionProvider'])
    s = spec.numpy()
    y = run('pre.onnx').run(None, {'mix_spec': s})[0]  # [T, F, D]
    for i in range(len(m.layers)):
        y = batched(run(f'time_{i:02}.onnx'), np.ascontiguousarray(y.transpose(1, 0, 2)), a.time_batch).transpose(1, 0, 2)
        y = batched(run(f'freq_{i:02}.onnx'), np.ascontiguousarray(y), a.freq_batch)
    got = run('post.onnx').run(None, {'x': y, 'mix_spec': s})[0]
    att.Attend.forward = grouped_attend(30)
    ref = whole(m, spec).numpy()
    e = got - ref
    snr = 10 * np.log10((ref ** 2).mean() / (e ** 2).mean())
    print(f'split ONNX Runtime vs unsplit PyTorch: max abs {np.abs(e).max():.3e}, SNR {snr:.1f} dB')
    if snr < 80:
        sys.exit(f'converted graphs do not match PyTorch; left in {tmp}')
    manifest = ''.join(f'{sha256(tmp / n)}  {n}\n' for n in names)
    (tmp / 'manifest.txt').write_text(manifest)
    tmp.rename(a.out)
    print(f'saved {a.out}\nmanifest sha256 {hashlib.sha256(manifest.encode()).hexdigest()}')


if __name__ == '__main__':
    main()
