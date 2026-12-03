"""Extract mixture/vocals from the HF MUSDB18-HQ parquet test split into test/<track>/<stem>.wav,
cutting each track to the SEG-second window with the most vocal energy (deterministic)."""
# Data: https://huggingface.co/datasets/danjacobellis/musdb18HQ revision 7950781147516a3b1411310274175ff98ab8f062,
# data/validation-000NN-of-00022.parquet (its "validation" split holds the 50 MUSDB18-HQ test tracks).
import io, sys, glob
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, soundfile as sf
src, out, seg = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
tracks = {}
for f in sorted(glob.glob(f"{src}/validation-*.parquet")):
    t = pq.read_table(f, columns=['audio', 'path', 'instrument'])
    for row in t.to_pylist():
        if row['instrument'] in ('mixture', 'vocals'):
            name = Path(row['path']).parent.name if '/' in row['path'] else row['path']
            tracks.setdefault(name, {})[row['instrument']] = row['audio']['bytes']
print(len(tracks), 'tracks', list(tracks)[:3])
for name, st in sorted(tracks.items()):
    if set(st) != {'mixture', 'vocals'}: print('skip', name, list(st)); continue
    mix, sr = sf.read(io.BytesIO(st['mixture']), dtype='float32', always_2d=True)
    voc, _ = sf.read(io.BytesIO(st['vocals']), dtype='float32', always_2d=True)
    n = int(seg * sr); hop = sr
    if len(mix) > n:
        e = np.convolve((voc ** 2).sum(1), np.ones(hop), 'valid')[::hop]
        win = n // hop
        energy = np.convolve(e, np.ones(win), 'valid')
        s = int(np.argmax(energy)) * hop
        mix, voc = mix[s:s + n], voc[s:s + n]
    d = out / 'test' / name; d.mkdir(parents=True, exist_ok=True)
    sf.write(d / 'mixture.wav', mix, sr, subtype='FLOAT'); sf.write(d / 'vocals.wav', voc, sr, subtype='FLOAT')
print('done')