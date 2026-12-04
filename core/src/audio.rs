use crate::{Lang, messages::Msg};
use anyhow::{Context, Result, bail, ensure};
use std::{fs::File, path::Path};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error, formats::FormatOptions,
    io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

#[derive(Clone)]
pub struct Audio {
    pub channels: Vec<Vec<f32>>,
    pub rate: u32,
}

pub fn read(path: &Path, lang: Lang) -> Result<Audio> {
    let file = File::open(path).with_context(|| Msg::OpenAudio(path).text(lang))?;
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|x| x.to_str()) {
        hint.with_extension(ext);
    }
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )
        .with_context(|| Msg::ReadFormat(path).text(lang))?
        .format;
    let track = format
        .default_track()
        .with_context(|| Msg::NoAudioTrack.text(lang))?;
    let id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .with_context(|| Msg::ReadFormat(path).text(lang))?;
    let mut result: Option<Audio> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != id {
            continue;
        }
        let decoded = decoder
            .decode(&packet)
            .with_context(|| Msg::DecodeAudio.text(lang))?;
        let spec = *decoded.spec();
        let count = spec.channels.count();
        ensure!(count == 1 || count == 2, Msg::MonoStereoOnly.text(lang));
        let out = result.get_or_insert_with(|| Audio {
            channels: vec![Vec::new(); count],
            rate: spec.rate,
        });
        ensure!(
            out.rate == spec.rate && out.channels.len() == count,
            Msg::FormatChanged.text(lang)
        );
        let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buffer.copy_interleaved_ref(decoded);
        for frame in buffer.samples().chunks_exact(count) {
            for (c, &value) in frame.iter().enumerate() {
                ensure!(value.is_finite(), Msg::NonfiniteInput.text(lang));
                out.channels[c].push(value);
            }
        }
    }
    let audio = result.with_context(|| Msg::EmptyAudio.text(lang))?;
    ensure!(
        !audio.channels[0].is_empty() && audio.rate > 0,
        Msg::EmptyAudioOrRate.text(lang)
    );
    Ok(audio)
}

pub fn write(path: &Path, channels: &[Vec<f32>], rate: u32) -> Result<()> {
    ensure!(
        !channels.is_empty() && channels.iter().all(|c| c.len() == channels[0].len()),
        "Invalid channels"
    );
    let spec = hound::WavSpec {
        channels: channels.len() as u16,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for i in 0..channels[0].len() {
        for c in channels {
            if !c[i].is_finite() {
                bail!("Nonfinite output");
            }
            writer.write_sample(c[i])?;
        }
    }
    writer.finalize()?;
    Ok(())
}

/// Band-limited windowed-sinc resampling; kept in Rust, no external processes.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let len = (input.len() as f64 * ratio).ceil() as usize;
    let cutoff = ratio.min(1.0) * 0.95;
    let radius = (32.0 / cutoff).ceil() as isize;
    let mut result = Vec::with_capacity(len);
    for i in 0..len {
        let pos = i as f64 / ratio;
        let center = pos.floor() as isize;
        let (mut sum, mut norm) = (0.0, 0.0);
        for j in center - radius..=center + radius {
            let delta = pos - j as f64;
            let z = delta * cutoff;
            let sinc = if z.abs() < 1e-12 {
                1.0
            } else {
                (std::f64::consts::PI * z).sin() / (std::f64::consts::PI * z)
            };
            let w = sinc
                * cutoff
                * (0.5 + 0.5 * (std::f64::consts::PI * delta / (radius as f64 + 1.0)).cos());
            norm += w;
            if j >= 0 && (j as usize) < input.len() {
                sum += input[j as usize] as f64 * w;
            }
        }
        result.push((sum / norm) as f32);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn float_wav_round_trip_preserves_peaks() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("test.wav");
        let x = vec![vec![1.5, -1.5, 0.25], vec![0.1, 0.2, 0.3]];
        write(&p, &x, 48000).unwrap();
        let y = read(&p, Lang::En).unwrap();
        assert_eq!(y.rate, 48000);
        assert_eq!(y.channels, x);
    }
    #[test]
    fn resampling_preserves_passband_and_rejects_aliases() {
        let signal = |hz: f64| {
            (0..48000)
                .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / 48000.0).sin() as f32)
                .collect::<Vec<_>>()
        };
        let low = resample(&signal(1000.0), 48000, 22050);
        let high = resample(&signal(18000.0), 48000, 22050);
        assert_eq!(low.len(), 22050);
        let rms = |s: &[f32]| {
            (s[100..s.len() - 100]
                .iter()
                .map(|v| (*v as f64).powi(2))
                .sum::<f64>()
                / (s.len() - 200) as f64)
                .sqrt()
        };
        assert!((rms(&low) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.002);
        assert!(rms(&high) < 0.001);
    }
    #[test]
    fn same_rate_is_bit_exact() {
        let x = vec![0.1, 0.2, -1.5];
        assert_eq!(resample(&x, 44100, 44100), x);
    }
    #[test]
    fn rejects_nonfinite_input() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bad.wav");
        let mut w = hound::WavWriter::create(
            &p,
            hound::WavSpec {
                channels: 1,
                sample_rate: 44100,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        w.write_sample(f32::NAN).unwrap();
        w.finalize().unwrap();
        assert!(read(&p, Lang::En).is_err());
    }
}
