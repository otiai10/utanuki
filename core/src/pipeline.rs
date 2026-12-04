//! One separation run: audio file in, `vocals.wav` + `instrumental.wav` + `metadata.json` out.

use crate::{
    Lang, Reporter, audio, dsp,
    messages::Msg,
    model::{self, CoreMlUnits, Device},
};
use anyhow::{Result, ensure};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

/// Which model(s) separate the vocals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum Preset {
    /// The ensemble when the Leap Xe graphs exist, else Kim alone.
    Auto,
    Kim,
    Leapxe,
    Ensemble,
}

pub struct Options {
    pub preset: Preset,
    /// Kim Vocal 2 ONNX graph.
    pub kim_model: PathBuf,
    /// Directory of locally converted BS-RoFormer Leap Xe graphs.
    pub leapxe_model: PathBuf,
    /// Ensemble weight of Kim; Leap Xe gets the rest.
    pub kim_weight: f32,
    /// ONNX Runtime shared library (otherwise ORT_DYLIB_PATH).
    pub runtime: Option<PathBuf>,
    pub device: Device,
    pub gpu_id: i32,
    /// Fail when any ONNX node needs CPU fallback.
    pub strict_gpu: bool,
    pub threads: usize,
    /// Fraction of each chunk shared with the next.
    pub overlap: f64,
    /// Keep the runtime traces in the output directory.
    pub profile: bool,
    pub coreml_units: CoreMlUnits,
    /// Derived Core ML graph and compiled-model cache; defaults to `coreml/` next to the Kim model.
    pub coreml_dir: Option<PathBuf>,
    pub coreml_cache: bool,
    /// Language of the errors and status lines.
    pub lang: Lang,
}

/// Separate `input` into a new directory `output`, which must not exist yet.
/// Nothing is written to `output` unless the whole run succeeds.
pub fn separate(
    input: &Path,
    output: &Path,
    opts: &Options,
    reporter: &dyn Reporter,
) -> Result<()> {
    let lang = opts.lang;
    ensure!(opts.threads > 0, Msg::ThreadsPositive.text(lang));
    ensure!(opts.gpu_id >= 0, Msg::GpuIdNonnegative.text(lang));
    ensure!(
        opts.overlap.is_finite() && (0.0..=0.875).contains(&opts.overlap),
        Msg::OverlapRange.text(lang)
    );
    ensure!(!output.exists(), Msg::OutputExists(output).text(lang));
    let original = audio::read(input, lang)?;
    ensure!(
        opts.kim_weight.is_finite() && (0.0..=1.0).contains(&opts.kim_weight),
        Msg::KimWeightRange.text(lang)
    );
    let preset = match opts.preset {
        Preset::Auto if opts.leapxe_model.is_dir() => Preset::Ensemble,
        Preset::Auto => {
            reporter.log(&Msg::KimOnly(&opts.leapxe_model).text(lang));
            Preset::Kim
        }
        p => p,
    };
    let models: Vec<(&model::Spec, &Path, f32)> = match preset {
        Preset::Kim => vec![(&model::KIM, opts.kim_model.as_path(), 1.0)],
        Preset::Leapxe => vec![(&model::LEAPXE, opts.leapxe_model.as_path(), 1.0)],
        _ => vec![
            (&model::KIM, opts.kim_model.as_path(), opts.kim_weight),
            (
                &model::LEAPXE,
                opts.leapxe_model.as_path(),
                1.0 - opts.kim_weight,
            ),
        ],
    };
    // Validate input and models before loading any runtime/GPU resources.
    for (spec, path, _) in &models {
        model::verify(spec, path, lang)?;
    }
    model::init(opts.runtime.as_deref(), lang)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let stage = tempfile::tempdir_in(parent)?;
    let coreml = model::CoreMlOptions {
        units: opts.coreml_units,
        dir: opts.coreml_dir.clone().unwrap_or_else(|| {
            opts.kim_model
                .parent()
                .unwrap_or(Path::new("."))
                .join("coreml")
        }),
        cache: opts.coreml_cache,
    };
    let mut mixture: Vec<Vec<f32>> = original
        .channels
        .iter()
        .map(|c| audio::resample(c, original.rate, dsp::RATE))
        .collect();
    if mixture.len() == 1 {
        mixture.push(mixture[0].clone());
    }
    reporter.log(
        &Msg::Input {
            duration: &crate::duration(std::time::Duration::from_secs_f64(
                original.channels[0].len() as f64 / original.rate as f64,
            )),
            rate: original.rate,
            channels: original.channels.len(),
            models: &models
                .iter()
                .map(|(spec, _, w)| {
                    Msg::InputModel {
                        name: spec.name,
                        weight: *w,
                        chunks: dsp::chunk_count(mixture[0].len(), opts.overlap, spec.geometry),
                    }
                    .text(lang)
                })
                .collect::<Vec<_>>()
                .join(" + "),
        }
        .text(lang),
    );
    let started = Instant::now();
    let mut blended = vec![vec![0.0f32; mixture[0].len()]; 2];
    let mut reports = Vec::new();
    let mut device = opts.device;
    for (i, (spec, path, weight)) in models.iter().enumerate() {
        let profile_dir = stage.path().join(format!("ort{i}"));
        std::fs::create_dir_all(&profile_dir)?;
        let label = format!("[{}/{}] {}", i + 1, models.len(), spec.name);
        let load_started = Instant::now();
        let may_compile =
            cfg!(target_os = "macos") && matches!(opts.device, Device::Auto | Device::Coreml);
        reporter.busy(
            &Msg::Loading {
                label: &label,
                may_compile,
            }
            .text(lang),
        );
        let runner = model::Runner::new(
            spec,
            path,
            model::RunOptions {
                requested: opts.device,
                threads: opts.threads,
                gpu_id: opts.gpu_id,
                strict: opts.strict_gpu,
                profile_dir: &profile_dir,
                keep_traces: opts.profile,
                coreml: &coreml,
                reporter,
                lang,
            },
        );
        reporter.idle();
        let mut runner = runner?;
        let selected = runner.device;
        device = selected;
        let load_seconds = load_started.elapsed().as_secs_f64();
        reporter.log(
            &Msg::Ready {
                label: &label,
                device: selected.label(),
                seconds: load_seconds,
            }
            .text(lang),
        );
        let model_started = Instant::now();
        reporter.start(
            &label,
            dsp::chunk_count(mixture[0].len(), opts.overlap, spec.geometry),
            runner.steps_per_chunk(),
        );
        let separated = dsp::separate(&mixture, opts.overlap, spec.geometry, |s| {
            let out = runner.infer(s);
            reporter.chunk_done();
            out
        })?;
        reporter.finish();
        let separation_seconds = model_started.elapsed().as_secs_f64();
        for (out, channel) in blended.iter_mut().zip(&separated) {
            for (o, v) in out.iter_mut().zip(channel) {
                *o += weight * v;
            }
        }
        let model::Trace {
            provider_us,
            provider_nodes,
        } = runner.finish()?;
        let gpu_nodes = provider_nodes
            .iter()
            .filter(|(p, _)| p.as_str() != "CPUExecutionProvider")
            .map(|(_, v)| *v)
            .sum::<u64>();
        ensure!(
            selected == Device::Cpu || gpu_nodes > 0,
            Msg::NoGpuNodes.text(lang)
        );
        // Counts are trace events: a fused Core ML partition counts once per run, so also show time share.
        let total_us: f64 = provider_us.values().sum();
        let share: BTreeMap<&str, String> = provider_us
            .iter()
            .map(|(p, us)| {
                (
                    p.as_str(),
                    format!("{:.1}%", 100.0 * us / total_us.max(1.0)),
                )
            })
            .collect();
        reporter.log(
            &Msg::ProviderEvents {
                label: &label,
                events: &format!("{provider_nodes:?}"),
                share: &format!("{share:?}"),
            }
            .text(lang),
        );
        reports.push(serde_json::json!({"model":spec.name,"model_sha256":spec.sha,"weight":weight,
            "chunk":spec.geometry.chunk,"stft_hop":spec.geometry.hop,"provider_selected":selected.label(),
            "provider_node_events":provider_nodes,"provider_duration_us":provider_us,
            "session_load_seconds":load_seconds,"separation_seconds":separation_seconds}));
    }
    if device == Device::Coreml {
        reporter.log(&Msg::CoreMlScheduling.text(lang));
    }
    let mut vocals: Vec<Vec<f32>> = blended
        .iter()
        .map(|c| audio::resample(c, dsp::RATE, original.rate))
        .collect();
    if original.channels.len() == 1 {
        vocals = vec![
            vocals[0]
                .iter()
                .zip(&vocals[1])
                .map(|(a, b)| (a + b) * 0.5)
                .collect(),
        ];
    }
    let len = original.channels[0].len();
    for c in &mut vocals {
        c.resize(len, 0.0);
    }
    let rest: Vec<Vec<f32>> = original
        .channels
        .iter()
        .zip(&vocals)
        .map(|(x, v)| x.iter().zip(v).map(|(a, b)| a - b).collect())
        .collect();
    audio::write(&stage.path().join("vocals.wav"), &vocals, original.rate)?;
    audio::write(&stage.path().join("instrumental.wav"), &rest, original.rate)?;
    let preset_label = format!("{preset:?}").to_lowercase();
    let metadata = serde_json::json!({"version":env!("CARGO_PKG_VERSION"),"preset":preset_label,"models":reports,
        "device_requested":opts.device.label(),"provider_selected":device.label(),
        "gpu_id":opts.gpu_id,"strict_gpu":opts.strict_gpu,
        "sample_rate":original.rate,"model_sample_rate":dsp::RATE,"channels":original.channels.len(),"frames":len,
        "subtype":"FLOAT","overlap":opts.overlap,"separation_seconds":started.elapsed().as_secs_f64(),
        "coreml_units":(device == Device::Coreml).then(|| format!("{:?}", opts.coreml_units).to_lowercase())});
    std::fs::write(
        stage.path().join("metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    // Atomic directory reservation prevents accidental overwrites, including concurrent runs.
    std::fs::create_dir(output)?;
    let profiles: Vec<String> = (0..models.len())
        .filter(|_| opts.profile)
        .map(|i| format!("ort{i}"))
        .collect();
    for file in ["vocals.wav", "instrumental.wav", "metadata.json"]
        .into_iter()
        .chain(profiles.iter().map(String::as_str))
    {
        std::fs::rename(stage.path().join(file), output.join(file))?;
    }
    reporter.log(
        &Msg::Saved {
            output,
            total: &crate::duration(started.elapsed()),
        }
        .text(lang),
    );
    Ok(())
}
