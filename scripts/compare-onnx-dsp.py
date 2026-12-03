"""Development-only: isolate utanuki's Rust DSP from the model.

Runs the same pinned ONNX graph through Python onnxruntime, with STFT/iSTFT from torch and
chunking/overlap-add from reference_engine.separate. Compares to Rust vocals and to the
PyTorch fp32 checkpoint output (written by compare-fp16-weights.py).

python scripts/compare-onnx-dsp.py MODEL.onnx INPUT_44100_STEREO.wav RUST/vocals.wav TORCH32_vocals.wav OUT.json
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, soundfile as sf, torch, onnxruntime as ort
from reference_engine import separate
model_path, inp, rust, torch32, out = sys.argv[1:6]
so = ort.SessionOptions(); so.intra_op_num_threads = 8
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
s = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
win = torch.hann_window(2048, periodic=True)
def model(chunk):  # chunk: [1,2,T]
    x = chunk[0]
    S = torch.stft(x, 2048, 441, 2048, win, center=True, pad_mode='reflect', return_complex=True)  # [2,1025,801]
    spec = torch.stack([S[0].real, S[0].imag, S[1].real, S[1].imag])[None].numpy().astype(np.float32)
    o = torch.from_numpy(s.run(None, {'mix_spec': spec})[0][0])
    Z = torch.complex(o[[0, 2]], o[[1, 3]])
    y = torch.istft(Z, 2048, 441, 2048, win, center=True, length=x.shape[-1])
    return y[None]
x, _ = sf.read(inp, dtype='float32', always_2d=True)
y = separate(x.T, model, 'cpu').T.astype(np.float64)
r, _ = sf.read(rust, dtype='float64', always_2d=True)
t, _ = sf.read(torch32, dtype='float64', always_2d=True)
def cmp(a, b):
    e = a - b
    return {'max_abs': float(np.abs(e).max()), 'rms': float(np.sqrt((e**2).mean())),
            'snr_db': float(10*np.log10((b**2).mean()/max((e**2).mean(), 1e-30)))}
res = {'rust_vs_pyonnx': cmp(r, y), 'pyonnx_vs_torch32': cmp(y, t)}
print(json.dumps(res, indent=2)); open(out, 'w').write(json.dumps(res, indent=2))
