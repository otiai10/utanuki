mod progress;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use utanuki_core::{
    Preset,
    model::{self, CoreMlUnits, Device},
    runtime,
};

#[derive(Parser)]
#[command(
    name = "utanuki",
    version,
    about = "Local Rust vocal/instrumental separation"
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
    /// 0.15 was best for utanuki's graphs at overlap 0.75 on 16 MUSDB clips (0.3 was chosen with PyTorch).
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
    coreml_units: CoreMlUnits,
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
        Some(Command::DownloadModel { output }) => {
            return model::download(&model::KIM, &output, &progress::Terminal::default());
        }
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
    let output = args.output.unwrap_or_else(|| {
        input.with_file_name(format!(
            "{}_stems",
            input.file_stem().unwrap_or_default().to_string_lossy()
        ))
    });
    utanuki_core::separate(
        &input,
        &output,
        &utanuki_core::Options {
            preset: args.preset,
            kim_model: args.model,
            leapxe_model: args.leapxe_model,
            kim_weight: args.kim_weight,
            runtime: args.runtime,
            device: args.device,
            gpu_id: args.gpu_id,
            strict_gpu: args.strict_gpu,
            threads: args.threads,
            overlap: args.overlap,
            profile: args.profile,
            coreml_units: args.coreml_units,
            coreml_dir: args.coreml_dir,
            coreml_cache: !args.no_coreml_cache,
        },
        &progress::Terminal::default(),
    )
}

fn main() {
    if let Err(e) = run() {
        eprintln!("utanuki: {e:#}");
        std::process::exit(1);
    }
}
