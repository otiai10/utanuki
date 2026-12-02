# Validation — 2026-11-25 JST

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
