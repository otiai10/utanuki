use anyhow::{Result, ensure};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{f64::consts::PI, sync::Arc};

pub const RATE: u32 = 44100;
pub const FFT: usize = 2048;
pub const BINS: usize = FFT / 2 + 1;

/// Per-model chunking: samples per model call and STFT hop (n_fft is always 2048).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub chunk: usize,
    pub hop: usize,
}
impl Geometry {
    /// Frames of a centered STFT over one chunk.
    pub const fn frames(self) -> usize {
        self.chunk / self.hop + 1
    }
    /// Values per spectrum in utanuki's interleaved layout.
    pub const fn spec_len(self) -> usize {
        BINS * 2 * self.frames() * 2
    }
}

pub struct Transform {
    forward: Arc<dyn rustfft::Fft<f32>>,
    inverse: Arc<dyn rustfft::Fft<f32>>,
    window: Vec<f32>,
    chunk: usize,
    hop: usize,
    frames: usize,
}

fn reflect(i: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let period = 2 * (len - 1) as isize;
    let j = i.rem_euclid(period) as usize;
    if j < len { j } else { period as usize - j }
}

impl Transform {
    pub fn new(geometry: Geometry) -> Self {
        let mut planner = FftPlanner::new();
        Self {
            chunk: geometry.chunk,
            hop: geometry.hop,
            frames: geometry.frames(),
            forward: planner.plan_fft_forward(FFT),
            inverse: planner.plan_fft_inverse(FFT),
            window: (0..FFT)
                .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / FFT as f64).cos()) as f32)
                .collect(),
        }
    }

    /// Model layout: [1, frequency * channel, frame, real/imag].
    pub fn stft(&self, channels: &[Vec<f32>]) -> Vec<f32> {
        let (chunk, hop, frames) = (self.chunk, self.hop, self.frames);
        let mut spec = vec![0.0; BINS * 2 * frames * 2];
        let mut buffer = vec![Complex32::default(); FFT];
        for (c, channel) in channels.iter().enumerate() {
            for t in 0..frames {
                for (j, v) in buffer.iter_mut().enumerate() {
                    let i = reflect((t * hop + j) as isize - (FFT / 2) as isize, chunk);
                    *v = Complex32::new(channel[i] * self.window[j], 0.0);
                }
                self.forward.process(&mut buffer);
                for (f, v) in buffer.iter().take(BINS).enumerate() {
                    let k = ((f * 2 + c) * frames + t) * 2;
                    spec[k] = v.re;
                    spec[k + 1] = v.im;
                }
            }
        }
        spec
    }

    pub fn istft(&self, spec: &[f32]) -> Vec<Vec<f32>> {
        let (chunk, hop, frames) = (self.chunk, self.hop, self.frames);
        let n = (frames - 1) * hop + FFT;
        let mut output = vec![vec![0.0f32; n]; 2];
        let mut weight = vec![0.0f32; n];
        let mut buffer = vec![Complex32::default(); FFT];
        for t in 0..frames {
            for j in 0..FFT {
                weight[t * hop + j] += self.window[j] * self.window[j];
            }
            for (c, out) in output.iter_mut().enumerate() {
                for (f, v) in buffer.iter_mut().take(BINS).enumerate() {
                    let k = ((f * 2 + c) * frames + t) * 2;
                    *v = Complex32::new(spec[k], spec[k + 1]);
                }
                for f in BINS..FFT {
                    buffer[f] = buffer[FFT - f].conj();
                }
                self.inverse.process(&mut buffer);
                for j in 0..FFT {
                    out[t * hop + j] += buffer[j].re / FFT as f32 * self.window[j];
                }
            }
        }
        output
            .iter()
            .map(|out| {
                (0..chunk)
                    .map(|i| out[i + FFT / 2] / weight[i + FFT / 2])
                    .collect()
            })
            .collect()
    }
}

/// Model calls `separate` makes for `len` samples.
pub fn chunk_count(len: usize, overlap: f64, geometry: Geometry) -> usize {
    let hop = (geometry.chunk as f64 * (1.0 - overlap)).round() as usize;
    (geometry.chunk / 2 + len).div_ceil(hop)
}

pub fn separate<F>(
    audio: &[Vec<f32>],
    overlap: f64,
    geometry: Geometry,
    mut infer: F,
) -> Result<Vec<Vec<f32>>>
where
    F: FnMut(Vec<f32>) -> Result<Vec<f32>>,
{
    ensure!(
        audio.len() == 2 && !audio[0].is_empty() && audio[0].len() == audio[1].len(),
        "Expected nonempty stereo"
    );
    ensure!(
        overlap.is_finite() && (0.0..=0.875).contains(&overlap),
        "Overlap must be 0..=0.875"
    );
    let len = audio[0].len();
    let chunk_len = geometry.chunk;
    let pad = chunk_len / 2;
    let hop = (chunk_len as f64 * (1.0 - overlap)).round() as usize;
    let padded_len = len + 2 * pad;
    let window: Vec<f32> = (0..chunk_len)
        .map(|i| {
            ((0.5 - 0.5 * (2.0 * PI * i as f64 / (chunk_len - 1) as f64).cos()) as f32).max(1e-3)
        })
        .collect();
    let mut out = vec![vec![0.0f32; len]; 2];
    let mut weights = vec![0.0f32; len];
    let transform = Transform::new(geometry);
    for start in (0..pad + len).step_by(hop) {
        let mut chunk = vec![vec![0.0; chunk_len]; 2];
        for (c, samples) in chunk.iter_mut().enumerate() {
            for (j, v) in samples.iter_mut().enumerate() {
                let i = start + j;
                if i >= pad && i < pad + len {
                    *v = audio[c][i - pad];
                }
            }
        }
        let spec = transform.stft(&chunk);
        let spec = infer(spec)?;
        ensure!(
            spec.len() == geometry.spec_len(),
            "Unexpected model output size"
        );
        ensure!(
            spec.iter().all(|v| v.is_finite()),
            "Model produced nonfinite samples"
        );
        let pred = transform.istft(&spec);
        for j in 0..chunk_len.min(padded_len - start) {
            let i = start + j;
            if i >= pad && i < pad + len {
                weights[i - pad] += window[j];
                for c in 0..2 {
                    out[c][i - pad] += pred[c][j] * window[j];
                }
            }
        }
    }
    for channel in &mut out {
        for (v, w) in channel.iter_mut().zip(&weights) {
            *v /= w;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    const KIM: Geometry = Geometry {
        chunk: 352800,
        hop: 441,
    };
    // Not a multiple of the hop: the last frame only partly covers the chunk.
    const LEAP: Geometry = Geometry {
        chunk: 881559,
        hop: 512,
    };
    #[test]
    fn stft_round_trip() {
        for g in [KIM, LEAP] {
            let x: Vec<f32> = (0..g.chunk)
                .map(|i| ((i as f64 * 0.071).sin() * 0.2) as f32)
                .collect();
            let t = Transform::new(g);
            let y = t.istft(&t.stft(&[x.clone(), x.clone()]));
            assert_eq!(y[0].len(), g.chunk);
            assert!(x.iter().zip(&y[0]).all(|(a, b)| (a - b).abs() < 2e-6));
        }
    }
    #[test]
    fn identity_spectrum_short_signal_and_boundaries() {
        for g in [KIM, LEAP] {
            for n in [1, 1025, g.chunk + 123] {
                let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.033).sin() * 0.2).collect();
                let y = separate(&[x.clone(), x.clone()], 0.5, g, Ok).unwrap();
                assert_eq!(y[0].len(), n);
                let mut calls = 0;
                separate(&[x.clone(), x.clone()], 0.5, g, |s| {
                    calls += 1;
                    Ok(s)
                })
                .unwrap();
                assert_eq!(calls, chunk_count(n, 0.5, g));
                assert!(x.iter().zip(&y[0]).all(|(a, b)| (a - b).abs() < 2e-6));
            }
        }
    }
}
