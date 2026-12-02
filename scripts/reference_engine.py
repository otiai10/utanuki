"""Pinned Kim Vocal 2 inference with normalized overlap-add."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SAMPLE_RATE = 44100
CHUNK_SIZE = 352800
REPOSITORY = "KimberleyJSN/melbandroformer"
REVISION = "ac9b0614ab3cd7f77219e18ba494dfd93956c348"
SHA256 = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
        # MPS complex STFT support varies; CPU is the reliable Mac default.
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(requested)


def load_model(device: torch.device, checkpoint: Path | None = None, offline=False):
    from bs_roformer import MelBandRoformer
    from huggingface_hub import hf_hub_download

    path = checkpoint or Path(hf_hub_download(
        REPOSITORY, "MelBandRoformer.ckpt", revision=REVISION,
        local_files_only=offline,
    ))
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Checkpoint SHA-256 mismatch; expected the pinned Kim Vocal 2 weights")
    model = MelBandRoformer(
        dim=384, depth=6, stereo=True, num_stems=1,
        time_transformer_depth=1, freq_transformer_depth=1,
        num_bands=60, dim_head=64, heads=8,
        attn_dropout=0, ff_dropout=0, flash_attn=True,
        dim_freqs_in=1025, sample_rate=SAMPLE_RATE,
        stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
        stft_normalized=False, mask_estimator_depth=2,
        match_input_audio_length=True,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def read_audio(path: Path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError("Input audio is empty")
    if audio.shape[1] not in (1, 2):
        raise ValueError("Only mono and stereo inputs are supported")
    if not np.isfinite(audio).all():
        raise ValueError("Input contains NaN or infinite samples")
    return audio.T, rate


def resample(audio: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target:
        return audio
    factor = math.gcd(source, target)
    return resample_poly(audio, target // factor, source // factor, axis=-1).astype(np.float32)


def separate(audio: np.ndarray, model, device, *, chunk_size=CHUNK_SIZE,
             overlap=0.5, progress=None) -> np.ndarray:
    """Return stereo vocals at 44.1 kHz. Keep only one model chunk on device."""
    if chunk_size < 2048 or not 0 <= overlap < 1:
        raise ValueError("chunk_size must be >= 2048 and overlap must be in [0, 1)")
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] == 0:
        raise ValueError("Expected nonempty stereo audio [2, samples]")
    hop = max(1, round(chunk_size * (1 - overlap)))
    pad = chunk_size // 2
    padded = np.pad(audio, ((0, 0), (pad, pad)))
    output = np.zeros_like(padded)
    weights = np.zeros(padded.shape[-1], dtype=np.float32)
    # A positive window also handles overlap=0 without uncovered samples.
    window = np.maximum(np.hanning(chunk_size), 1e-3).astype(np.float32)
    starts = range(0, padded.shape[-1], hop)
    with torch.inference_mode():
        for index, start in enumerate(starts):
            count = min(chunk_size, padded.shape[-1] - start)
            chunk = np.zeros((2, chunk_size), dtype=np.float32)
            chunk[:, :count] = padded[:, start:start + count]
            pred = model(torch.from_numpy(chunk[None]).to(device))
            if pred.ndim == 4 and pred.shape[1] == 1:
                pred = pred[:, 0]
            if pred.shape != (1, 2, chunk_size):
                raise ValueError(f"Unexpected model output shape: {tuple(pred.shape)}")
            values = pred[0].float().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Model produced nonfinite samples")
            output[:, start:start + count] += values[:, :count] * window[:count]
            weights[start:start + count] += window[:count]
            if progress:
                progress(index + 1, len(starts))
    return (output / weights)[..., pad:pad + audio.shape[-1]]


def restore(vocals: np.ndarray, original: np.ndarray, rate: int):
    vocals = resample(vocals, SAMPLE_RATE, rate)
    if original.shape[0] == 1:
        vocals = vocals.mean(axis=0, keepdims=True)
    length = original.shape[-1]
    vocals = np.pad(vocals, ((0, 0), (0, max(0, length - vocals.shape[-1]))))[:, :length]
    return vocals, original - vocals
