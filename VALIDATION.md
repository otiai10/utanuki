# Validation

utanuki was called YAVI (command `yavi`) until 2026-12-03. The dated records below keep the
name used at the time; file paths are updated to the current layout.

## 2026-12-03 — Kim + Leap Xe ensemble, macOS (Apple Silicon, 48 GB)

### Model choice (MUSDB18-HQ, PyTorch reference)

50 MUSDB18-HQ test tracks (Hugging Face parquet mirror), one 45 s window per track with the most
vocal energy (the clip-extraction script was lost with a temporary directory). Whole-clip SDR,
MVSEP style, not museval. 50% overlap, Hann overlap-add, as YAVI. PyTorch on MPS with the original
checkpoints (`scripts/eval/`).

| Config | Vocals mean | Vocals median | Instrumental mean |
|---|---:|---:|---:|
| Kim Vocal 2, 8 s chunks | 12.28 | 12.89 | 17.09 |
| Leap Xe, 20 s chunks (881559) | 12.84 | 13.70 | 17.64 |
| Leap Xe, 8 s chunks (352768) | 12.26 | — | — |
| 0.3 Kim + 0.7 Leap Xe | 12.99 | — | — |
| 0.3 Kim + 0.7 Leap Xe, Leap Xe at 8 s | 12.56 | — | — |

The 0.3 weight was chosen on the same 50 clips it is reported on, so 12.99 is optimistic.
The two ensemble rows and the 8 s Leap Xe row were computed from cached estimates that were lost
with a temporary directory; only the per-model result files for the first two rows survive.
Leap Xe's training data is not published; overlap with MUSDB18 cannot be ruled out.
The ensemble was also approved by listening on one song (the user's reference).

### Overlap 0.5 vs 0.75 (YAVI itself, Core ML)

First 16 of the 50 clips above, run through the YAVI binary (`scripts/eval/utanuki_bench.py`;
clips from `scripts/eval/extract_hf.py`). Vocals SDR, dB (instrumental moves by the same amount).

| | 0.5 mean | 0.75 mean | Difference | Better at 0.75 |
|---|---:|---:|---:|---:|
| Kim | 12.041 | 12.092 | +0.052 | 16/16 |
| Leap Xe | 13.155 | 13.299 | +0.144 | 16/16 |
| 0.3 Kim + 0.7 Leap Xe | 13.176 | 13.258 | +0.083 | 16/16 |

The default overlap is now 0.75 (twice the model calls).

Ensemble weight on the same 16 clips (in-sample, so optimistic):

| Kim weight | 0 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---:|---:|---:|---:|---:|
| overlap 0.5 | 13.155 | 13.204 | 13.212 | 13.210 | 13.176 |
| overlap 0.75 | 13.299 | 13.324 | 13.322 | 13.310 | 13.258 |

With YAVI's graphs the best Kim weight is lower (0.1–0.15) than the 0.3 chosen with PyTorch; at 0.75,
0.3 Kim is below Leap Xe alone on average. The default is now 0.15 (user's decision, 2026-12-03);
it has not been checked on clips outside these 16. The approved listening render used 0.3
(`--kim-weight 0.3` reproduces it).

### Parity with the approved PyTorch output (full song, 2:58)

Reference: the approved PyTorch ensemble rendered from the ffmpeg decode of the song.

| YAVI run | Vocals SNR vs reference | Instrumental SNR | max abs |
|---|---:|---:|---:|
| CPU | 72.5 dB | 73.5 dB | 1.4e-3 |
| Core ML | 72.5 dB | 73.5 dB | 1.4e-3 |
| Core ML vs CPU | 129.0 dB | 130.0 dB | 1.3e-6 |

The residual comes from Kim (YAVI runs the audiojs float16-weight ONNX graph; the reference used
the float32 checkpoint, see below). The Leap Xe conversion matches PyTorch at 130 dB
(`convert-leapxe.py` checks the split graphs, batched and zero-padded as YAVI runs them, against
the unsplit network). Two conversions produced the same manifest SHA-256.

### Memory

| Run | Wall time | Peak phys footprint | Lowest system free memory |
|---|---:|---:|---:|
| Leap Xe as one graph, CPU, one 20 s chunk (Python ORT) | 27 s | 17.1 GB | — |
| Leap Xe as one graph, Core ML | — | machine ran out of memory | — |
| Leap Xe split, all 34 graphs loaded on Core ML | — | killed by the guard at 47 GB | 34% |
| Ensemble CPU, split, `--threads 8` | 926 s | 5.9 GB | 79% |
| Ensemble Core ML, empty cache (compiles Kim and 34 graphs) | 447 s | 8.1 GB | 78% |
| Ensemble Core ML, Kim cached, Leap Xe compiling | 349 s | 6.5 GB | 77% |
| Ensemble Core ML, split, cached | 287 s | 4.2 GB | 78% |

The one-graph CPU peak is not explained by live tensors (a trace-based estimate is about 2 GB);
RSS grows with each large intermediate through the first two layers and then plateaus.
Splitting bounds each run's working set regardless of the cause. Peak footprint for a single
time-attention graph grows with its batch (6 bands: 1.7 GB, 15 bands: 4.1 GB on CPU).
`--strict-gpu` fails for Leap Xe on Core ML: the time-attention graphs keep a few nodes on the CPU EP.
Measurements ran under a watchdog that kills the process when system free memory drops below 35–45%.

## 2026-12-02 — macOS (Apple Silicon, arm64), Rust 1.97.0

Build and checks: `cargo build --release --locked`, `cargo test --locked` (10 passed),
`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`: all pass.
`download-runtime --backend coreml` fetched `onnxruntime-1.32.0-cp312-cp312-macosx_14_0_arm64.whl`;
`devices` reports cpu and coreml available. `download-model` verified the pinned SHA-256.

### Test material

A 2:58 Japanese pop song, 44.1 kHz stereo. Only lalal.ai stems (vocals / no_vocals) were
available, so the mixture is rebuilt as `vocals + no_vocals` and lalal.ai stems serve as an
**external reference, not ground truth**. A mixture rebuilt from separated stems may be easier
to separate than the original master. Audio is not distributed. Excerpt: seconds 40–70.

### Separation agreement with the lalal.ai stems (SDR, higher = closer)

| Input | Vocals | Instrumental |
|---|---:|---:|
| 30 s excerpt | 22.26 dB | 24.29 dB |
| Full song | 22.81 dB | 23.81 dB |

Not yet evaluated by listening. Not a benchmark against isolated studio stems.

### Parity: where the previous "max abs error" failure comes from (30 s excerpt)

Same input, same chunking (8 s, 50% overlap, half-chunk zero padding, Hann OLA).

| Comparison | max abs | RMS | SNR |
|---|---:|---:|---:|
| Rust vs Python ONNX Runtime + torch STFT/iSTFT (same ONNX graph) | 8.0e-7 | 3.7e-8 | 132.5 dB |
| Python ONNX graph vs PyTorch fp32 checkpoint | 1.79e-3 | 1.5e-4 | 60.2 dB |
| Rust vs PyTorch fp32 checkpoint | 1.79e-3 | 1.5e-4 | 60.2 dB |
| PyTorch with all weights rounded to fp16 vs fp32 | 2.99e-3 | 1.5e-4 | 60.3 dB |
| Rust vs PyTorch fp16-rounded weights | 3.00e-3 | 2.1e-4 | 57.3 dB |

- **YAVI's Rust DSP (STFT, iSTFT, chunking, overlap-add) matches a torch implementation to
  float32 precision.** The whole deviation from the checkpoint comes from the ONNX graph.
- The deviation is the same size as rounding every weight to fp16, but Rust is *not* closer
  to the naively fp16-rounded model, so the export differs from naive rounding in which
  tensors were rounded or how ops were rewritten. The exact cause inside the graph is open.
- In the ONNX graph, 88 weight tensors (231M values) are float16 and 99 small tensors
  (372k values, e.g. norm scales and biases) stay float32; the export also splits attention
  and projections. Rounding *all* PyTorch parameters to fp16 is therefore not the same model.
- Effect on separation: SDR vs lalal.ai is 22.2615 dB (Rust) vs 22.2627 dB (PyTorch fp32).
  The 1e-3 peak-error gate still fails; it is kept as is.
- Tools: `scripts/compare-fp16-weights.py`, `scripts/compare-onnx-dsp.py`
  (torch 2.15.0, bs-roformer 0.3.10, onnxruntime 1.32.0, Python 3.12).

### Core ML (Apple Silicon GPU)

Root cause of the slow first Core ML attempt: ONNX Runtime's Core ML EP does not support
`ReduceL2`. The pinned graph has 334 of them, so Core ML got 6062 of 6396 nodes split into
38 partitions with CPU hops between them, and the graph was compiled from scratch on every run
(~83 s, 8.7 GB peak). Turning on the EP's compiled-model cache with that 38-partition graph
**broke later runs** (`Feature ... is required but not specified`), so it is not used.

Fix: for `--device coreml` only, YAVI derives a graph in Rust (`core/src/onnx_rewrite.rs`) that
replaces each `ReduceL2(x)` with `Sqrt(ReduceSum(x*x))`. The derived file is SHA-256 pinned
(`COREML_MODEL_SHA`), stored under `models/coreml/`, and carries a `COREML_CACHE_KEY`.
Core ML then takes the whole graph as one partition and the compiled cache works.
CPU/CUDA keep using the original pinned graph.

30 s excerpt, `--device coreml`, default `--coreml-units gpu`:

| Run | Session load | Separation | Wall | Peak RSS |
|---|---:|---:|---:|---:|
| CPU EP, 8 threads (reference) | <1 s | 53.9 s | 55 s | 4.0 GB |
| Core ML, first run (compile + cache) | 82.9 s | 9.5 s | 93.5 s | 9.0 GB |
| Core ML, cached | 1.3 s | 9.6 s | 11.8 s | 4.5 GB |
| Core ML `--coreml-units all` (Neural Engine), cached | 26.0 s | 9.7 s | 36.6 s | 10.0 GB |
| Core ML cached, `--strict-gpu` | 1.4 s | — | 12.2 s | 4.5 GB |

Full song (2:58): CPU 279.8 s / 5.9 GB vs Core ML cached **37.1 s / 4.5 GB**.

- Profile: 9 Core ML partition calls for 9 chunks, 100% of provider time on Core ML,
  0 CPU-EP nodes; `--strict-gpu` passes.
- Output vs CPU EP: max abs 2.7e-6 (30 s), 5.1e-7 (full), SNR > 130 dB. SDR vs lalal.ai unchanged.
- Each compute-unit setting has its own ~3.6 GB cache directory; the derived graph is 443 MB.
- Core ML decides internal CPU/GPU placement; the profile does not prove every op ran on the GPU.
- Measured on one Apple Silicon Mac; other Macs, macOS versions and ORT versions are untested.

### Runtime downloader

Wheel SHA-256 digests are now pinned in the binary (`PINNED_WHEELS`), not taken from the
index response. Re-tested `download-runtime --backend coreml` into a fresh directory on macOS.
`onnxruntime-directml` 1.32.0 does not exist on PyPI (last release 1.24.4), so
`--backend directml` now stops with a message to use `--runtime`. CUDA wheels exist only for
Linux/Windows.

## 2026-11-25 JST — Linux x86_64 (original session)

Final application name and command: **YAVI / yavi**. Rust, version 0.2.0.

## Passed

- `cargo test --locked`: 10 tests (6 unit + 4 CLI integration).
- `cargo clippy --locked --all-targets -- -D warnings`.
- `cargo fmt --check` and release build on Linux x86_64 / Rust 1.100.0.
- `download-runtime --backend cpu`: downloaded Microsoft ONNX Runtime 1.32.0
  native libraries, checked the wheel digest and wrote provenance; no Python installed.
- Pinned model SHA-256 verification, including cached `download-model` path.
- End-to-end Rust inference with the actual optimized Kim Vocal 2 graph,
  with Python removed from PATH and telemetry disabled.
- Input: 2-second singing-music excerpt, 44,100 Hz, stereo, 88,200 frames.
  Source: librosa's `fishin` example (Karissa Hobbs, Let's Go Fishin), seconds 10–12,
  resampled from 22,050 to 44,100 Hz for this comparison. Audio is not distributed here.
- Outputs: two finite 32-bit float WAV files, same rate, channels and length.
  Maximum reconstruction residual `abs(input - vocals - instrumental)`: **0.0**
  in this float32 calculation. Vocal RMS: **0.10808168** (not a silence-only fixture).
- Actual profile: **12,792 CPUExecutionProvider node events**; 2 overlapping 8-second
  padded chunks; separation pipeline wall time **43.10 seconds** with 4 CPU threads.
  This is a short-input smoke test, not a throughput benchmark or a GPU speed estimate.
- A CUDA request on the CPU-only runtime exits with an explicit error; no silent CPU fallback.

## PyTorch comparison: approximate, not exact

Compared to the original float32 checkpoint via `bs-roformer==0.3.10`, PyTorch 2.15.0+cpu,
SDPA enabled for memory efficiency, same chunk size, padding and normalized overlap-add.
The ONNX graph stores rounded float16 weights, while its arithmetic is float32.

| Metric | Measured |
|---|---:|
| Maximum absolute waveform difference | 0.0020755865 |
| RMS difference | 0.0005690042 |
| Output-to-reference SNR | 45.5731 dB |

The original strict gate required maximum absolute difference below 0.001 and SNR above
40 dB. **The maximum-error gate failed; the SNR gate passed.** We do not claim bit parity
or silently weaken the default threshold. The comparison script now exposes both
thresholds as explicit options, with the original defaults preserved.

These metrics compare implementations; they are not source-separation SDR against
isolated ground-truth vocals. Listening quality and broad music benchmarks are untested.

## Scope and constraints

- No physical CUDA, Core ML or DirectML hardware was available. GPU provider setup,
  selection, strict mode and execution-profile accounting are implemented; actual GPU
  compatibility, acceleration, VRAM use and output quality remain unvalidated.
- Linux/CPU is the tested platform. macOS and Windows CI configurations are provided,
  but hosted CI has not run because repository writes were rejected.
- Runtime downloader: CPU/Linux tested. Other platforms/backends depend on availability
  of the pinned vendor wheel; failures are explicit. Manual `--runtime` remains supported.
- Input decoding tested with WAV; other codec support comes from Symphonia and was not
  exhaustively exercised. Mono/resampling/alias suppression tested independently.
- A larger prior ONNX export exceeded this environment's resource budget. The final
  audiojs export splits large intermediate tensors and completed the same workload.
- An initial runtime invocation was stopped by automatic approval review for possible
  Microsoft telemetry. The application now calls `with_telemetry(false)` before model
  loading, and the final end-to-end run completed with that setting.
- GitHub repository `otiai10/yavi` exists, but the write API returned HTTP 403,
  `Resource not accessible by integration`. No source has been uploaded; no hosted CI
  success is claimed.
