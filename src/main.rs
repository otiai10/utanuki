mod audio;
mod dsp;
mod model;
mod onnx_rewrite;
mod progress;
mod runtime;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use model::Device;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(
    name = "yavi",
    version,
    about = "Yet Another Vocal Isolator — local Rust vocal/instrumental separation"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Audio file (WAV, FLAC, MP3, AAC/M4A, OGG; codec support depends on Symphonia).
    input: Option<PathBuf>,
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Which model(s) separate the vocals. `auto` uses the ensemble when the Leap Xe graph exists, else Kim.
    #[arg(long, value_enum, default_value = "auto")]
    preset: Preset,
    /// Kim Vocal 2 ONNX graph.
    #[arg(long, default_value = "models/kim-vocal-2.onnx")]
    model: PathBuf,
    /// Directory of locally converted BS-RoFormer Leap Xe graphs (scripts/convert-leapxe.py; not downloadable).
    #[arg(long, default_value = "models/leapxe")]
    leapxe_model: PathBuf,
    /// Ensemble weight of Kim; Leap Xe gets the rest. Vocals = w*Kim + (1-w)*LeapXe.
    /// 0.15 was best for YAVI's graphs at overlap 0.75 on 16 MUSDB clips (0.3 was chosen with PyTorch).
    #[arg(long, default_value_t = 0.15)]
    kim_weight: f32,
    /// Explicit ONNX Runtime shared library (otherwise ORT_DYLIB_PATH / system library).
    #[arg(long)]
    runtime: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    #[arg(long, default_value_t = 0)]
    gpu_id: i32,
    /// Fail when any ONNX node needs CPU fallback (Core ML may internally schedule CPU work).
    #[arg(long)]
    strict_gpu: bool,
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Fraction of each chunk shared with the next. 0.75 measured better than 0.5 on 16/16 MUSDB clips
    /// (vocals +0.05 dB Kim, +0.14 dB Leap Xe) at twice the model calls.
    #[arg(long, default_value_t = 0.75)]
    overlap: f64,
    /// Keep the runtime traces in the output directory (ort0/, ort1/: one file per loaded graph).
    #[arg(long)]
    profile: bool,
    /// Compute units Core ML may use (--device coreml/auto on macOS).
    #[arg(long, value_enum, default_value = "gpu")]
    coreml_units: model::CoreMlUnits,
    /// Directory for the derived Core ML graph and compiled-model cache.
    /// The first Core ML run compiles the graph (about 1.5 min, several GB RAM); later runs reuse it.
    /// Defaults to `coreml/` next to the model.
    #[arg(long)]
    coreml_dir: Option<PathBuf>,
    /// Disable the Core ML compiled-model cache.
    #[arg(long)]
    no_coreml_cache: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Preset {
    Auto,
    Kim,
    Leapxe,
    Ensemble,
}

#[derive(Subcommand)]
enum Command {
    /// Download native ONNX Runtime libraries only; no Python installation.
    DownloadRuntime {
        #[arg(long, default_value="cpu", value_parser=["cpu","coreml","cuda","directml"])]
        backend: String,
        #[arg(long, default_value = "runtime")]
        output: PathBuf,
    },
    /// Download and SHA-256-verify the pinned Kim Vocal 2 ONNX model (~464 MB).
    DownloadModel {
        #[arg(long, default_value = "models/kim-vocal-2.onnx")]
        output: PathBuf,
    },
    /// List providers compiled into the supplied runtime (not proof of working hardware).
    Devices {
        #[arg(long)]
        runtime: Option<PathBuf>,
    },
}

fn run() -> Result<()> {
    let args = Cli::parse();
    match args.command {
        Some(Command::DownloadRuntime { backend, output }) => {
            let path = runtime::download(&backend, &output)?;
            println!(
                "Runtime ready: {}\nUse --runtime \"{}\" or set ORT_DYLIB_PATH",
                path.display(),
                path.display()
            );
            return Ok(());
        }
        Some(Command::DownloadModel { output }) => return model::download(&model::KIM, &output),
        Some(Command::Devices { runtime }) => {
            model::init(runtime.as_deref())?;
            for (name, available) in model::available() {
                println!(
                    "{name}: {}",
                    if available {
                        "available in runtime"
                    } else {
                        "unavailable"
                    }
                );
            }
            return Ok(());
        }
        None => {}
    }
    let input = args.input.context("Provide an audio file, or use --help")?;
    ensure!(args.threads > 0, "--threads must be positive");
    ensure!(args.gpu_id >= 0, "--gpu-id must be nonnegative");
    ensure!(
        args.overlap.is_finite() && (0.0..=0.875).contains(&args.overlap),
        "--overlap must be 0..=0.875"
    );
    let output = args.output.unwrap_or_else(|| {
        input.with_file_name(format!(
            "{}_stems",
            input.file_stem().unwrap_or_default().to_string_lossy()
        ))
    });
    ensure!(
        !output.exists(),
        "Output exists: {}; select a new directory",
        output.display()
    );
    let original = audio::read(&input)?;
    ensure!(
        args.kim_weight.is_finite() && (0.0..=1.0).contains(&args.kim_weight),
        "--kim-weight must be 0..=1"
    );
    let preset = match args.preset {
        Preset::Auto if args.leapxe_model.is_dir() => Preset::Ensemble,
        Preset::Auto => {
            eprintln!(
                "Using Kim Vocal 2 only; {} not found (see scripts/convert-leapxe.py for the more accurate ensemble)",
                args.leapxe_model.display()
            );
            Preset::Kim
        }
        p => p,
    };
    let models: Vec<(&model::Spec, &Path, f32)> = match preset {
        Preset::Kim => vec![(&model::KIM, args.model.as_path(), 1.0)],
        Preset::Leapxe => vec![(&model::LEAPXE, args.leapxe_model.as_path(), 1.0)],
        _ => vec![
            (&model::KIM, args.model.as_path(), args.kim_weight),
            (
                &model::LEAPXE,
                args.leapxe_model.as_path(),
                1.0 - args.kim_weight,
            ),
        ],
    };
    // Validate input and models before loading any runtime/GPU resources.
    for (spec, path, _) in &models {
        model::verify(spec, path)?;
    }
    model::init(args.runtime.as_deref())?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let stage = tempfile::tempdir_in(parent)?;
    let coreml = model::CoreMlOptions {
        units: args.coreml_units,
        dir: args
            .coreml_dir
            .clone()
            .unwrap_or_else(|| args.model.parent().unwrap_or(Path::new(".")).join("coreml")),
        cache: !args.no_coreml_cache,
    };
    let mut mixture: Vec<Vec<f32>> = original
        .channels
        .iter()
        .map(|c| audio::resample(c, original.rate, dsp::RATE))
        .collect();
    if mixture.len() == 1 {
        mixture.push(mixture[0].clone());
    }
    progress::log(format!(
        "Input: {}, {} Hz, {} ch; {}",
        progress::duration(std::time::Duration::from_secs_f64(
            original.channels[0].len() as f64 / original.rate as f64
        )),
        original.rate,
        original.channels.len(),
        models
            .iter()
            .map(|(spec, _, w)| format!(
                "{} x{w:.2} ({} chunks)",
                spec.name,
                dsp::chunk_count(mixture[0].len(), args.overlap, spec.geometry)
            ))
            .collect::<Vec<_>>()
            .join(" + ")
    ));
    let started = Instant::now();
    let mut blended = vec![vec![0.0f32; mixture[0].len()]; 2];
    let mut reports = Vec::new();
    let mut device = args.device;
    for (i, (spec, path, weight)) in models.iter().enumerate() {
        let profile_dir = stage.path().join(format!("ort{i}"));
        std::fs::create_dir_all(&profile_dir)?;
        let label = format!("[{}/{}] {}", i + 1, models.len(), spec.name);
        let load_started = Instant::now();
        let may_compile =
            cfg!(target_os = "macos") && matches!(args.device, Device::Auto | Device::Coreml);
        let spin = progress::spinner(format!(
            "{label}: loading{}",
            if may_compile {
                " (the first Core ML run compiles the model and can take minutes)"
            } else {
                ""
            }
        ));
        let runner = model::Runner::new(
            spec,
            path,
            model::RunOptions {
                requested: args.device,
                threads: args.threads,
                gpu_id: args.gpu_id,
                strict: args.strict_gpu,
                profile_dir: &profile_dir,
                keep_traces: args.profile,
                coreml: &coreml,
            },
        );
        spin.finish_and_clear();
        let mut runner = runner?;
        let selected = runner.device;
        device = selected;
        let load_seconds = load_started.elapsed().as_secs_f64();
        progress::log(format!(
            "{label}: ready on {} in {load_seconds:.1}s",
            selected.label()
        ));
        let model_started = Instant::now();
        let mut task = progress::Task::new(
            label.clone(),
            dsp::chunk_count(mixture[0].len(), args.overlap, spec.geometry),
            runner.steps_per_chunk(),
        );
        runner.progress = Some(task.bar.clone());
        let separated = dsp::separate(&mixture, args.overlap, spec.geometry, |s| {
            let out = runner.infer(s);
            task.chunk_done();
            out
        })?;
        task.finish();
        runner.progress = None;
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
            "GPU provider selected but no GPU-provider nodes executed; no output saved. Try --device cpu explicitly"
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
        progress::log(format!(
            "{label}: executed provider events: {provider_nodes:?}; time share: {share:?}"
        ));
        reports.push(serde_json::json!({"model":spec.name,"model_sha256":spec.sha,"weight":weight,
            "chunk":spec.geometry.chunk,"stft_hop":spec.geometry.hop,"provider_selected":selected.label(),
            "provider_node_events":provider_nodes,"provider_duration_us":provider_us,
            "session_load_seconds":load_seconds,"separation_seconds":separation_seconds}));
    }
    if device == Device::Coreml {
        progress::log(
            "Core ML scheduling within an assigned node is controlled by Apple; the trace does not prove exclusive GPU execution.",
        );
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
        "device_requested":args.device.label(),"provider_selected":device.label(),
        "gpu_id":args.gpu_id,"strict_gpu":args.strict_gpu,
        "sample_rate":original.rate,"model_sample_rate":dsp::RATE,"channels":original.channels.len(),"frames":len,
        "subtype":"FLOAT","overlap":args.overlap,"separation_seconds":started.elapsed().as_secs_f64(),
        "coreml_units":(device == Device::Coreml).then(|| format!("{:?}", args.coreml_units).to_lowercase())});
    std::fs::write(
        stage.path().join("metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    // Atomic directory reservation prevents accidental overwrites, including concurrent runs.
    std::fs::create_dir(&output)?;
    let profiles: Vec<String> = (0..models.len())
        .filter(|_| args.profile)
        .map(|i| format!("ort{i}"))
        .collect();
    for file in ["vocals.wav", "instrumental.wav", "metadata.json"]
        .into_iter()
        .chain(profiles.iter().map(String::as_str))
    {
        std::fs::rename(stage.path().join(file), output.join(file))?;
    }
    progress::log(format!(
        "Saved {} ({} total)",
        output.display(),
        progress::duration(started.elapsed())
    ));
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("yavi: {e:#}");
        std::process::exit(1);
    }
}
