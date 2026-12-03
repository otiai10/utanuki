"""Development-only: compare Rust vocals with the PyTorch checkpoint in fp32 and with
all weights rounded to fp16, plus SDR against an external reference vocal stem.

python scripts/compare-fp16-weights.py INPUT_44100_STEREO.wav RUST/vocals.wav REF_vocals.wav OUT.json
Also writes OUT_torch32_vocals.wav for compare-onnx-dsp.py.
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, soundfile as sf, torch
from reference_engine import load_model, separate
inp, rust, rv, out = sys.argv[1:5]
x, rate = sf.read(inp, dtype='float32', always_2d=True); assert rate == 44100
torch.set_num_threads(8)
def run(model):
    t=time.time(); y=separate(x.T, model, 'cpu').T; return y.astype(np.float64), time.time()-t
m = load_model(torch.device('cpu'))
ref32, t32 = run(m)
with torch.no_grad():
    for p in m.parameters(): p.copy_(p.half().float())
    for b in m.buffers():
        if b.is_floating_point(): b.copy_(b.half().float())
ref16, t16 = run(m)
r, _ = sf.read(rust, dtype='float64', always_2d=True)
lv, _ = sf.read(rv, dtype='float64', always_2d=True)
def cmp(a, b):
    e = a - b
    return {'max_abs': float(np.abs(e).max()), 'rms': float(np.sqrt((e**2).mean())),
            'snr_db': float(10*np.log10((b**2).mean()/max((e**2).mean(),1e-30))),
            'p99_9_abs': float(np.quantile(np.abs(e), 0.999))}
def sdr(ref, est): return float(10*np.log10((ref**2).sum()/((ref-est)**2).sum()))
res = {'rust_vs_torch_fp32': cmp(r, ref32), 'rust_vs_torch_fp16w': cmp(r, ref16),
       'torch_fp16w_vs_fp32': cmp(ref16, ref32),
       'sdr_vs_lalal': {'rust': sdr(lv, r), 'torch_fp32': sdr(lv, ref32), 'torch_fp16w': sdr(lv, ref16)},
       'torch_seconds': {'fp32': t32, 'fp16w': t16},
       'versions': {'torch': torch.__version__}}
print(json.dumps(res, indent=2)); open(out, 'w').write(json.dumps(res, indent=2))
sf.write(out.replace('.json', '_torch32_vocals.wav'), ref32.astype(np.float32), 44100, subtype='FLOAT')
