"""Run the utanuki binary over MUSDB clips (extract_hf.py output) and score Kim, Leap Xe and their blend.

Each (preset, overlap) runs once per track into OUT/<preset>_o<overlap>/<track>/ and is skipped when present,
so the run can be resumed. Scores use the same whole-clip SDR as evaluate.py.
usage: utanuki_bench.py UTANUKI DATA_DIR OUT_DIR --overlaps 0.5 0.75 [--device coreml] [--runtime LIB] [--kim-weight 0.3]
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, soundfile as sf


def sdr(ref, est):
    return float(10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - est) ** 2), 1e-12)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('utanuki'); p.add_argument('data', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--overlaps', type=float, nargs='+', default=[0.5])
    p.add_argument('--presets', nargs='+', default=['kim', 'leapxe'])
    p.add_argument('--device', default='coreml'); p.add_argument('--runtime')
    p.add_argument('--kim-weight', type=float, default=0.3); p.add_argument('--limit', type=int)
    a = p.parse_args()
    tracks = sorted(d for d in (a.data / 'test').iterdir() if (d / 'mixture.wav').exists())[:a.limit]
    jobs = [(pr, o, t) for o in a.overlaps for pr in a.presets for t in tracks]
    todo = [j for j in jobs if not (a.out / f'{j[0]}_o{j[1]}' / j[2].name / 'vocals.wav').exists()]
    started, done = time.time(), 0
    for preset, overlap, t in todo:
        dest = a.out / f'{preset}_o{overlap}' / t.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [a.utanuki, str(t / 'mixture.wav'), '-o', str(dest), '--preset', preset, '--overlap', str(overlap), '--device', a.device]
        if a.runtime:
            cmd += ['--runtime', a.runtime]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'{cmd}\n{r.stderr[-2000:]}')
        done += 1
        el = time.time() - started
        print(f'[{done}/{len(todo)}] {preset} o{overlap} {t.name[:40]}  {el / 60:.1f} min elapsed, ~{el / done * (len(todo) - done) / 60:.0f} min left', flush=True)

    results = {}
    for overlap in a.overlaps:
        rows = []
        for t in tracks:
            mix, _ = sf.read(t / 'mixture.wav', dtype='float64', always_2d=True)
            voc, _ = sf.read(t / 'vocals.wav', dtype='float64', always_2d=True)
            est = {pr: sf.read(a.out / f'{pr}_o{overlap}' / t.name / 'vocals.wav', dtype='float64', always_2d=True)[0] for pr in a.presets}
            if {'kim', 'leapxe'} <= set(est):
                est['ensemble'] = a.kim_weight * est['kim'] + (1 - a.kim_weight) * est['leapxe']
            rows.append({'track': t.name, **{f'{k}_vocals': sdr(voc, e) for k, e in est.items()},
                         **{f'{k}_instrum': sdr(mix - voc, mix - e) for k, e in est.items()}})
        keys = [k for k in rows[0] if k != 'track']
        results[str(overlap)] = {'mean': {k: float(np.mean([r[k] for r in rows])) for k in keys},
                                 'median': {k: float(np.median([r[k] for r in rows])) for k in keys}, 'rows': rows}
        print(f'overlap {overlap} ({len(rows)} tracks):')
        for k in keys:
            print(f'  {k:18s} mean {results[str(overlap)]["mean"][k]:7.3f}  median {results[str(overlap)]["median"][k]:7.3f}')
    if len(a.overlaps) > 1:
        base = str(a.overlaps[0])
        for o in a.overlaps[1:]:
            for k in results[base]['mean']:
                d = [r1[k] - r0[k] for r0, r1 in zip(results[base]['rows'], results[str(o)]['rows'])]
                print(f'  o{o} - o{base} {k:18s} mean {np.mean(d):+.3f} dB, better on {sum(x > 0 for x in d)}/{len(d)} tracks')
    json.dump(results, open(a.out / 'scores.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
