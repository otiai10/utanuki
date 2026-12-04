mod help_ja;
mod progress;

use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use std::path::PathBuf;
use utanuki_core::{
    Lang, Preset, describe,
    model::{self, CoreMlUnits, Device},
    paths, runtime,
};

/// Where help puts each option, by role. Japanese help uses the same groups (see `help_ja`).
const SEPARATION: &str = "Separation";
const HARDWARE: &str = "Hardware";
const FILES: &str = "Files (found automatically after `utanuki setup`)";
const DIAGNOSTICS: &str = "Cache and diagnostics";

const USAGE: &str =
    "utanuki [OPTIONS] <INPUT>\n       utanuki setup [--backend <BACKEND>] [--check]";
const ENVIRONMENT: &str = "\
Environment:
  UTANUKI_HOME    Where `utanuki setup` puts the runtime and models [default: ~/.utanuki]
  ORT_DYLIB_PATH  ONNX Runtime library to use when --runtime is not given";

#[derive(Parser)]
#[command(
    name = "utanuki",
    version,
    about = "Local Rust vocal/instrumental separation",
    override_usage = USAGE,
    after_help = ENVIRONMENT,
    disable_help_subcommand = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Audio file (WAV, FLAC, MP3, AAC/M4A, OGG; codec support depends on Symphonia).
    input: Option<PathBuf>,
    /// Output directory. Defaults to `<input name>_stems` next to the input.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Which model(s) separate the vocals. `auto` uses the ensemble when the Leap Xe graph exists, else Kim.
    #[arg(long, value_enum, default_value = "auto", help_heading = SEPARATION)]
    preset: Preset,
    /// Ensemble weight of Kim; Leap Xe gets the rest. Vocals = w*Kim + (1-w)*LeapXe.
    /// 0.15 was best for utanuki's graphs at overlap 0.75 on 16 MUSDB clips (0.3 was chosen with PyTorch).
    #[arg(long, default_value_t = 0.15, help_heading = SEPARATION)]
    kim_weight: f32,
    /// Fraction of each chunk shared with the next. 0.75 measured better than 0.5 on 16/16 MUSDB clips
    /// (vocals +0.05 dB Kim, +0.14 dB Leap Xe) at twice the model calls.
    #[arg(long, default_value_t = 0.75, help_heading = SEPARATION)]
    overlap: f64,
    /// Where to run the models. `auto` takes CUDA, then Core ML (macOS), then DirectML (Windows),
    /// whichever the runtime offers, else the CPU.
    #[arg(long, value_enum, default_value = "auto", help_heading = HARDWARE)]
    device: Device,
    /// Which GPU to use when there are several.
    #[arg(long, default_value_t = 0, help_heading = HARDWARE)]
    gpu_id: i32,
    /// Fail when any ONNX node needs CPU fallback (Core ML may internally schedule CPU work).
    #[arg(long, help_heading = HARDWARE)]
    strict_gpu: bool,
    /// CPU threads.
    #[arg(long, default_value_t = 4, help_heading = HARDWARE)]
    threads: usize,
    /// Compute units Core ML may use (--device coreml/auto on macOS).
    #[arg(long, value_enum, default_value = "gpu", help_heading = HARDWARE)]
    coreml_units: CoreMlUnits,
    /// Kim Vocal 2 ONNX graph. Defaults to models/kim-vocal-2.onnx in the working directory if it
    /// exists, else in utanuki's data directory (where `utanuki setup` puts it).
    #[arg(long, help_heading = FILES)]
    model: Option<PathBuf>,
    /// Directory of locally converted BS-RoFormer Leap Xe graphs (scripts/convert-leapxe.py; not downloadable).
    /// Defaults to models/leapxe in the working directory if it exists, else in the data directory.
    #[arg(long, help_heading = FILES)]
    leapxe_model: Option<PathBuf>,
    /// Explicit ONNX Runtime shared library (otherwise ORT_DYLIB_PATH, then the one `utanuki setup` installed).
    #[arg(long, help_heading = FILES)]
    runtime: Option<PathBuf>,
    /// Keep the runtime traces in the output directory (ort0/, ort1/: one file per loaded graph).
    #[arg(long, help_heading = DIAGNOSTICS)]
    profile: bool,
    /// Directory for the derived Core ML graph and compiled-model cache.
    /// The first Core ML run compiles the graph (about 1.5 min, several GB RAM); later runs reuse it.
    /// Defaults to `coreml/` next to the model.
    #[arg(long, help_heading = DIAGNOSTICS)]
    coreml_dir: Option<PathBuf>,
    /// Disable the Core ML compiled-model cache.
    #[arg(long, help_heading = DIAGNOSTICS)]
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

/// The command line in the language of the help.
fn cli(lang: Lang) -> clap::Command {
    let command = Cli::command();
    match lang {
        Lang::Ja => help_ja::localize(command),
        Lang::En => command,
    }
}

fn run(lang: Lang) -> Result<()> {
    let args = Cli::from_arg_matches(&cli(lang).get_matches()).unwrap_or_else(|e| e.exit());
    match args.command {
        Some(Command::Setup { backend, check }) => {
            return if check {
                check_setup(&args.runtime, &args.model, &args.leapxe_model, lang)
            } else {
                setup(&backend, lang)
            };
        }
        None => {}
    }
    let input = args.input.with_context(|| {
        lang.pick(
            "音声ファイルを指定してください（--help で使い方を表示します）",
            "Provide an audio file, or use --help",
        )
    })?;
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
        &progress::Terminal::new(lang),
    )
}

/// Where the runtime came from, in the order `model::init` looks.
fn find_runtime(explicit: &Option<PathBuf>, lang: Lang) -> Option<(PathBuf, String)> {
    if let Some(path) = explicit {
        return Some((path.clone(), "--runtime".into()));
    }
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
        return Some((PathBuf::from(path), "ORT_DYLIB_PATH".into()));
    }
    let (library, backend) = runtime::installed(&paths::runtime_dir().ok()?)?;
    Some((
        library,
        lang.pick(
            format!("`utanuki setup` で入れたもの、バックエンド {backend}"),
            format!("installed by `utanuki setup`, backend {backend}"),
        ),
    ))
}

fn found(exists: bool, lang: Lang) -> &'static str {
    if exists {
        lang.pick("あり", "found")
    } else {
        lang.pick("なし", "not found")
    }
}

/// `text` in parentheses after a path: full-width in Japanese.
fn note(text: &str, lang: Lang) -> String {
    lang.pick(format!("（{text}）"), format!(" ({text})"))
}

/// `utanuki setup --check`: report the state of this machine without downloading anything.
fn check_setup(
    explicit_runtime: &Option<PathBuf>,
    model: &Option<PathBuf>,
    leapxe: &Option<PathBuf>,
    lang: Lang,
) -> Result<()> {
    println!(
        "{} {}",
        lang.pick("データの場所:", "Data directory:"),
        paths::data_dir()?.display()
    );
    let runtime = find_runtime(explicit_runtime, lang);
    match &runtime {
        Some((path, source)) => println!(
            "{} {}{}",
            lang.pick("ランタイム:", "Runtime:"),
            path.display(),
            note(
                &format!(
                    "{source}{}{}",
                    lang.pick("、", "; "),
                    found(path.is_file(), lang)
                ),
                lang
            )
        ),
        None => println!(
            "{}",
            lang.pick(
                "ランタイム: なし（`utanuki setup` を実行してください）",
                "Runtime: not found (run `utanuki setup`)",
            )
        ),
    }
    let kim = model
        .clone()
        .unwrap_or_else(|| paths::model("kim-vocal-2.onnx"));
    println!(
        "{} {}{}",
        lang.pick("モデル、Kim Vocal 2:", "Model, Kim Vocal 2:"),
        kim.display(),
        note(found(kim.is_file(), lang), lang)
    );
    let leapxe = leapxe.clone().unwrap_or_else(|| paths::model("leapxe"));
    println!(
        "{} {}{}",
        lang.pick("モデル、Leap Xe（任意）:", "Model, Leap Xe (optional):"),
        leapxe.display(),
        note(found(leapxe.is_dir(), lang), lang)
    );
    match runtime {
        Some((path, _)) if path.is_file() => {
            model::init(Some(&path))?;
            println!(
                "{}",
                lang.pick(
                    "このランタイムにあるバックエンド（ハードウェアで動く証明ではありません）:",
                    "Backends in this runtime (not proof of working hardware):",
                )
            );
            for (name, available) in model::available() {
                println!(
                    "  {name}: {}",
                    if available {
                        lang.pick("使える", "available")
                    } else {
                        lang.pick("使えない", "unavailable")
                    }
                );
            }
        }
        _ => println!(
            "{}",
            lang.pick(
                "バックエンド: ランタイムが見つかるまで分かりません",
                "Backends: unknown until a runtime is found",
            )
        ),
    }
    Ok(())
}

fn setup(backend: &str, lang: Lang) -> Result<()> {
    let data = paths::data_dir()?;
    println!(
        "{} {}",
        lang.pick("データの場所:", "Data directory:"),
        data.display()
    );
    let runtime_label = lang.pick("ランタイム:", "Runtime:");
    let backend = match backend {
        "auto" => {
            let chosen = runtime::auto_backend();
            println!("{runtime_label} {chosen} (auto)");
            if chosen == "cpu" {
                println!(
                    "{}",
                    lang.pick(
                        "  NVIDIA の GPU なら: utanuki setup --backend cuda（対応するドライバ、CUDA、cuDNN が必要。実機ではまだ確かめていません）",
                        "  For an NVIDIA GPU: utanuki setup --backend cuda (needs a compatible driver, CUDA and cuDNN; not yet verified on hardware)",
                    )
                );
                if cfg!(windows) {
                    println!(
                        "{}",
                        lang.pick(
                            "  DirectML なら: DirectML 版の ONNX Runtime を入れて --runtime を渡してください（ダウンロードはできません）",
                            "  For DirectML: install a DirectML build of ONNX Runtime and pass --runtime (not downloadable)",
                        )
                    );
                }
            }
            chosen
        }
        other => {
            println!("{runtime_label} {other}");
            other
        }
    };
    let (library, downloaded) = runtime::ensure(
        backend,
        &paths::runtime_dir()?,
        &progress::Terminal::new(lang),
    )?;
    println!(
        "  {} {}",
        if downloaded {
            lang.pick("入れました:", "Installed")
        } else {
            lang.pick("取得済み:", "Already installed:")
        },
        library.display()
    );
    let models = paths::models_dir()?;
    println!("{} Kim Vocal 2", lang.pick("モデル:", "Model:"));
    model::download(
        &model::KIM,
        &models.join("kim-vocal-2.onnx"),
        &progress::Terminal::new(lang),
    )?;
    let leapxe = models.join("leapxe");
    println!(
        "{}",
        lang.pick(
            format!(
                "準備ができました。試すには: utanuki song.wav\nより正確なアンサンブルを使うには、BS-RoFormer Leap Xe を {} に変換してください（README を参照）。",
                leapxe.display()
            ),
            format!(
                "Ready. Try: utanuki song.wav\nFor the more accurate ensemble, convert BS-RoFormer Leap Xe into {} (see the README).",
                leapxe.display()
            ),
        )
    );
    Ok(())
}

fn main() {
    let lang = Lang::from_env();
    if let Err(e) = run(lang) {
        eprintln!("utanuki: {}", describe(&e, lang));
        std::process::exit(1);
    }
}
