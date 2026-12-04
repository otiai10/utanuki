mod progress;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use utanuki_core::{
    Preset,
    model::{self, CoreMlUnits, Device},
    paths, runtime,
};

#[derive(Parser)]
#[command(
    name = "utanuki",
    version,
    about = "Local Rust vocal/instrumental separation",
    disable_help_subcommand = true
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
    /// Kim Vocal 2 ONNX graph. Defaults to models/kim-vocal-2.onnx in the working directory if it
    /// exists, else in utanuki's data directory (where `utanuki setup` puts it).
    #[arg(long)]
    model: Option<PathBuf>,
    /// Directory of locally converted BS-RoFormer Leap Xe graphs (scripts/convert-leapxe.py; not downloadable).
    /// Defaults to models/leapxe in the working directory if it exists, else in the data directory.
    #[arg(long)]
    leapxe_model: Option<PathBuf>,
    /// Ensemble weight of Kim; Leap Xe gets the rest. Vocals = w*Kim + (1-w)*LeapXe.
    /// 0.15 was best for utanuki's graphs at overlap 0.75 on 16 MUSDB clips (0.3 was chosen with PyTorch).
    #[arg(long, default_value_t = 0.15)]
    kim_weight: f32,
    /// Explicit ONNX Runtime shared library (otherwise ORT_DYLIB_PATH, then the one `utanuki setup` installed).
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
    /// Set up this machine once: download the ONNX Runtime and the Kim Vocal 2 model (~464 MB),
    /// both SHA-256-verified, into utanuki's data directory. Safe to run again.
    Setup {
        /// Which runtime to install. `auto` is coreml on macOS and cpu elsewhere.
        #[arg(long, default_value = "auto", value_parser = ["auto", "cpu", "coreml", "cuda", "directml"])]
        backend: String,
        /// Download nothing: show where the runtime and models are, where the runtime was found,
        /// and which backends it offers.
        #[arg(long)]
        check: bool,
    },
}

fn run() -> Result<()> {
    let args = Cli::parse();
    match args.command {
        Some(Command::Setup { backend, check }) => {
            return if check {
                check_setup(&args.runtime, &args.model, &args.leapxe_model)
            } else {
                setup(&backend)
            };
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
            kim_model: args
                .model
                .unwrap_or_else(|| paths::model("kim-vocal-2.onnx")),
            leapxe_model: args.leapxe_model.unwrap_or_else(|| paths::model("leapxe")),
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

/// Where the runtime came from, in the order `model::init` looks.
fn find_runtime(explicit: &Option<PathBuf>) -> Option<(PathBuf, String)> {
    if let Some(path) = explicit {
        return Some((path.clone(), "--runtime".into()));
    }
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
        return Some((PathBuf::from(path), "ORT_DYLIB_PATH".into()));
    }
    let (library, backend) = runtime::installed(&paths::runtime_dir().ok()?)?;
    Some((
        library,
        format!("installed by `utanuki setup`, backend {backend}"),
    ))
}

fn found(exists: bool) -> &'static str {
    if exists { "found" } else { "not found" }
}

/// `utanuki setup --check`: report the state of this machine without downloading anything.
fn check_setup(
    explicit_runtime: &Option<PathBuf>,
    model: &Option<PathBuf>,
    leapxe: &Option<PathBuf>,
) -> Result<()> {
    println!("Data directory: {}", paths::data_dir()?.display());
    let runtime = find_runtime(explicit_runtime);
    match &runtime {
        Some((path, source)) => println!(
            "Runtime: {} ({}; {})",
            path.display(),
            source,
            found(path.is_file())
        ),
        None => println!("Runtime: not found (run `utanuki setup`)"),
    }
    let kim = model
        .clone()
        .unwrap_or_else(|| paths::model("kim-vocal-2.onnx"));
    println!(
        "Model, Kim Vocal 2: {} ({})",
        kim.display(),
        found(kim.is_file())
    );
    let leapxe = leapxe.clone().unwrap_or_else(|| paths::model("leapxe"));
    println!(
        "Model, Leap Xe (optional): {} ({})",
        leapxe.display(),
        found(leapxe.is_dir())
    );
    match runtime {
        Some((path, _)) if path.is_file() => {
            model::init(Some(&path))?;
            println!("Backends in this runtime (not proof of working hardware):");
            for (name, available) in model::available() {
                println!(
                    "  {name}: {}",
                    if available {
                        "available"
                    } else {
                        "unavailable"
                    }
                );
            }
        }
        _ => println!("Backends: unknown until a runtime is found"),
    }
    Ok(())
}

fn setup(backend: &str) -> Result<()> {
    let data = paths::data_dir()?;
    println!("Data directory: {}", data.display());
    let backend = match backend {
        "auto" => {
            let chosen = runtime::auto_backend();
            println!("Runtime: {chosen} (auto)");
            if chosen == "cpu" {
                println!(
                    "  For an NVIDIA GPU: utanuki setup --backend cuda (needs a compatible driver, CUDA and cuDNN; not yet verified on hardware)"
                );
                if cfg!(windows) {
                    println!(
                        "  For DirectML: install a DirectML build of ONNX Runtime and pass --runtime (not downloadable)"
                    );
                }
            }
            chosen
        }
        other => {
            println!("Runtime: {other}");
            other
        }
    };
    let (library, downloaded) = runtime::ensure(
        backend,
        &paths::runtime_dir()?,
        &progress::Terminal::default(),
    )?;
    println!(
        "  {} {}",
        if downloaded {
            "Installed"
        } else {
            "Already installed:"
        },
        library.display()
    );
    let kim = paths::models_dir()?.join("kim-vocal-2.onnx");
    println!("Model: Kim Vocal 2");
    model::download(&model::KIM, &kim, &progress::Terminal::default())?;
    println!(
        "Ready. Try: utanuki song.wav\nFor the more accurate ensemble, convert BS-RoFormer Leap Xe into {} (see the README).",
        paths::models_dir()?.join("leapxe").display()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("utanuki: {e:#}");
        std::process::exit(1);
    }
}
