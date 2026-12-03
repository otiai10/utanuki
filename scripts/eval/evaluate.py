"""Separate MUSDB18-HQ test tracks with one model config and score vocals/instrumental SDR.

SDR = 10 log10(sum(ref^2) / sum((ref - est)^2)) over the whole track (MVSEP-style, not museval).
DATA_DIR/test/<track>/{mixture,vocals}.wav, 44.1 kHz stereo.
usage: evaluate.py MODEL DATA_DIR OUT_DIR [--device mps] [--chunk N] [--overlap 0.5] [--limit N]
"""
import argparse, json, resource, time, contextlib
from pathlib import Path
import numpy as np, soundfile as sf, torch
import models


@contextlib.contextmanager
def msst_istft(length, zero_dc):
    """Match MSST inference: pass length to istft and zero the DC bin (pip bs-roformer omits both)."""
    orig = torch.istft

    def patched(x, *a, **k):
        if zero_dc:
            x = x.clone()
            x[:, 0] = 0
        k.setdefault('length', length)
        return orig(x, *a, **k)
    torch.istft = patched
    try:
        yield
    finally:
        torch.istft = orig


def separate(audio, model, chunk, overlap, device, msst):
    """audio [2, T] float32 -> vocals [2, T]. Hann-weighted overlap-add, half-chunk zero padding (as utanuki)."""
    hop = max(1, round(chunk * (1 - overlap)))
    pad = chunk // 2
    x = np.pad(audio, ((0, 0), (pad, pad)))
    out = np.zeros_like(x, dtype=np.float64)
    w = np.zeros(x.shape[-1])
    win = np.maximum(np.hanning(chunk), 1e-3)
    with torch.inference_mode():
        for start in range(0, x.shape[-1], hop):
            n = min(chunk, x.shape[-1] - start)
            c = np.zeros((2, chunk), np.float32)
            c[:, :n] = x[:, start:start + n]
            with msst_istft(chunk, msst) if msst else contextlib.nullcontext():
                y = model(torch.from_numpy(c[None]).to(device))
            y = y.reshape(2, -1).float().cpu().numpy()
            m = min(n, y.shape[-1])
            out[:, start:start + m] += y[:, :m] * win[:m]
            w[start:start + m] += win[:m]
    return (out / np.maximum(w, 1e-8))[:, pad:pad + audio.shape[-1]]


def sdr(ref, est):
    return float(10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - est) ** 2), 1e-12)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model'); p.add_argument('data'); p.add_argument('out')
    p.add_argument('--device', default='mps'); p.add_argument('--chunk', type=int)
    p.add_argument('--overlap', type=float, default=0.5); p.add_argument('--limit', type=int)
    a = p.parse_args()
    model, chunk = models.load(a.model, a.device)
    chunk = a.chunk or chunk
    tag = f"{a.model}_c{chunk}_o{a.overlap}_{a.device}"
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    tracks = sorted(d for d in Path(a.data, 'test').iterdir() if (d / 'vocals.wav').exists() and (d / 'mixture.wav').exists())
    tracks = tracks[:a.limit] if a.limit else tracks
    rows, total_audio, total_time = [], 0.0, 0.0
    for t in tracks:
        mix, sr = sf.read(t / 'mixture.wav', dtype='float32', always_2d=True)
        voc, _ = sf.read(t / 'vocals.wav', dtype='float64', always_2d=True)
        assert sr == 44100
        est_file = out / f"{t.name}.npy"
        t0 = time.time()
        if est_file.exists():
            est = np.load(est_file).astype(np.float64)
            dt = None
        else:
            est = separate(mix.T, model, chunk, a.overlap, a.device, msst=(a.model != 'kim')).T
            if a.device == 'mps':
                torch.mps.synchronize()
            dt = time.time() - t0
            np.save(est_file, est.astype(np.float32))
        inst_ref = mix.astype(np.float64) - voc
        r = {'track': t.name, 'vocals': sdr(voc, est), 'instrum': sdr(inst_ref, mix - est), 'seconds': dt, 'audio_seconds': len(mix) / sr}
        rows.append(r)
        if dt:
            total_time += dt
            total_audio += r['audio_seconds']
        print(f"{t.name[:40]:40s} voc {r['vocals']:6.2f}  inst {r['instrum']:6.2f}  {dt or 0:6.1f}s", flush=True)
    v = [r['vocals'] for r in rows]
    i = [r['instrum'] for r in rows]
    summary = {'config': tag, 'tracks': len(rows), 'vocals_mean': float(np.mean(v)), 'vocals_median': float(np.median(v)),
               'instrum_mean': float(np.mean(i)), 'instrum_median': float(np.median(i)),
               'realtime_factor': (total_time / total_audio) if total_audio else None,
               'peak_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9}
    print(json.dumps(summary, indent=2))
    json.dump({'summary': summary, 'rows': rows}, open(out / 'result.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
