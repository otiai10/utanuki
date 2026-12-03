"""Score weighted averages of two runs' cached vocal estimates (evaluate.py output dirs).
usage: ensemble.py DATA_DIR RUN_A RUN_B"""
import sys
from pathlib import Path
import numpy as np, soundfile as sf
data, a, b = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sdr = lambda r, e: 10 * np.log10(np.sum(r ** 2) / np.sum((r - e) ** 2))
tracks = sorted(d for d in (data / 'test').iterdir() if (a / f"{d.name}.npy").exists() and (b / f"{d.name}.npy").exists())
cache = []
for t in tracks:
    mix, _ = sf.read(t / 'mixture.wav', dtype='float64', always_2d=True)
    voc, _ = sf.read(t / 'vocals.wav', dtype='float64', always_2d=True)
    cache.append((mix, voc, np.load(a / f"{t.name}.npy").astype(np.float64), np.load(b / f"{t.name}.npy").astype(np.float64)))
print(f"{len(cache)} tracks")
for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]:
    v = [sdr(voc, w * ea + (1 - w) * eb) for mix, voc, ea, eb in cache]
    i = [sdr(mix - voc, mix - (w * ea + (1 - w) * eb)) for mix, voc, ea, eb in cache]
    print(f"weight {a.name.split('_')[0]}={w:.1f}: vocals mean {np.mean(v):.3f} median {np.median(v):.3f} | instrum mean {np.mean(i):.3f}")
