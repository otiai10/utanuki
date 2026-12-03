"""Development-only parity check. The utanuki application never starts Python.

pip install torch==2.15.0 bs-roformer==0.3.10 huggingface-hub numpy scipy soundfile
python scripts/compare-reference.py INPUT_44100_STEREO.wav RUST_OUTPUT/vocals.wav
"""
import argparse
import json
import numpy as np
import soundfile as sf
import torch
from reference_engine import load_model, separate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('input')
parser.add_argument('rust_vocals')
parser.add_argument('--max-abs-error', type=float, default=1e-3, help='Strict peak-error threshold; default is not guaranteed by fp16 weights')
parser.add_argument('--min-snr-db', type=float, default=40.0)
args = parser.parse_args()
x, rate = sf.read(args.input, dtype='float32', always_2d=True)
y, out_rate = sf.read(args.rust_vocals, dtype='float32', always_2d=True)
assert rate == out_rate == 44100 and x.shape[1] == 2
# Fix the comparison rate to isolate inference/STFT from different resamplers.
torch.set_num_threads(4)
model = load_model(torch.device('cpu'))
ref = separate(x.T, model, 'cpu').T
assert ref.shape == y.shape
error = y.astype(np.float64) - ref
rms = float(np.sqrt(np.mean(error**2)))
peak = float(np.max(np.abs(error)))
signal_power = float(np.mean(ref.astype(np.float64)**2))
snr = float(10*np.log10(max(signal_power, 1e-30)/max(float(np.mean(error**2)), 1e-30)))
print(json.dumps({'max_abs_error': peak, 'rms_error': rms, 'output_snr_db': snr}, indent=2))
assert peak < args.max_abs_error and (signal_power < 1e-12 or snr > args.min_snr_db), 'Parity gate failed (see VALIDATION.md for measured fp16 rounding error)'
