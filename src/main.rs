mod audio;
mod dsp;
mod model;
mod onnx_rewrite;
mod runtime;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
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
    #[arg(long, default_value = "models/kim-vocal-2.onnx")]
    model: PathBuf,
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
    #[arg(long, default_value_t = 0.5)]
    overlap: f64,
    /// Keep the runtime trace in the output directory.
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
        Some(Command::DownloadModel { output }) => return model::download(&output),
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
    // Validate input and model before loading any runtime/GPU resources.
    model::verify(&args.model)?;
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
    let load_started = Instant::now();
    let (mut session, device) = model::session(
        &args.model,
        args.device,
        args.threads,
        args.gpu_id,
        args.strict_gpu,
        &stage.path().join("ort"),
        &coreml,
    )?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    eprintln!("Session ready in {load_seconds:.1}s");
    let mut mixture: Vec<Vec<f32>> = original
        .channels
        .iter()
        .map(|c| audio::resample(c, original.rate, dsp::RATE))
        .collect();
    if mixture.len() == 1 {
        mixture.push(mixture[0].clone());
    }
    let started = Instant::now();
    let separated = dsp::separate(&mixture, args.overlap, |spec| {
        model::infer(&mut session, spec)
    })?;
    let mut vocals: Vec<Vec<f32>> = separated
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
    let trace = session.end_profiling()?;
    let events: serde_json::Value = serde_json::from_reader(std::fs::File::open(&trace)?)?;
    let mut provider_us: BTreeMap<String, f64> = BTreeMap::new();
    let mut provider_nodes: BTreeMap<String, u64> = BTreeMap::new();
    for event in events.as_array().context("Invalid runtime trace")? {
        if let Some(provider) = event.pointer("/args/provider").and_then(|v| v.as_str()) {
            *provider_us.entry(provider.into()).or_default() +=
                event["dur"].as_f64().unwrap_or(0.0);
            *provider_nodes.entry(provider.into()).or_default() += 1;
        }
    }
    let gpu_nodes = provider_nodes
        .iter()
        .filter(|(p, _)| p.as_str() != "CPUExecutionProvider")
        .map(|(_, v)| *v)
        .sum::<u64>();
    ensure!(
        device == Device::Cpu || gpu_nodes > 0,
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
    eprintln!("Executed provider events: {provider_nodes:?}; time share: {share:?}");
    if device == Device::Coreml {
        eprintln!(
            "Core ML scheduling within an assigned node is controlled by Apple; the trace does not prove exclusive GPU execution."
        );
    }
    audio::write(&stage.path().join("vocals.wav"), &vocals, original.rate)?;
    audio::write(&stage.path().join("instrumental.wav"), &rest, original.rate)?;
    let metadata = serde_json::json!({"version":env!("CARGO_PKG_VERSION"),"model":"Kim Vocal 2",
        "model_sha256":model::MODEL_SHA,"device_requested":args.device.label(),"provider_selected":device.label(),
        "gpu_id":args.gpu_id,"strict_gpu":args.strict_gpu,"provider_node_events":provider_nodes,"provider_duration_us":provider_us,
        "sample_rate":original.rate,"model_sample_rate":dsp::RATE,"channels":original.channels.len(),"frames":len,
        "subtype":"FLOAT","overlap":args.overlap,"separation_seconds":started.elapsed().as_secs_f64(),"session_load_seconds":load_seconds,
        "coreml_units":(device == Device::Coreml).then(|| format!("{:?}", args.coreml_units).to_lowercase())});
    std::fs::write(
        stage.path().join("metadata.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    if args.profile {
        std::fs::copy(&trace, stage.path().join("profile.json"))?;
    }
    // Atomic directory reservation prevents accidental overwrites, including concurrent runs.
    std::fs::create_dir(&output)?;
    for file in ["vocals.wav", "instrumental.wav", "metadata.json"]
        .into_iter()
        .chain(args.profile.then_some("profile.json"))
    {
        std::fs::rename(stage.path().join(file), output.join(file))?;
    }
    eprintln!("Saved {}", output.display());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("yavi: {e:#}");
        std::process::exit(1);
    }
}
