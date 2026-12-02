use crate::dsp::{BINS, FRAMES};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use ort::{
    execution_providers::{
        CPUExecutionProvider, CUDAExecutionProvider, CoreMLExecutionProvider,
        DirectMLExecutionProvider, ExecutionProvider,
        coreml::{CoreMLComputeUnits, CoreMLModelFormat},
    },
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::Duration,
};

pub const MODEL_URL: &str = "https://huggingface.co/audiojs/mel-roformer/resolve/c1aba02c00a0bee852d6754fe6ede8164f90a4b3/mel-roformer.fp16.onnx";
pub const MODEL_SHA: &str = "adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef";

pub fn verify(path: &Path) -> Result<()> {
    let mut reader = File::open(path).with_context(|| {
        format!(
            "Open model {}; run `yavi download-model` first",
            path.display()
        )
    })?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    ensure!(
        format!("{:x}", hash.finalize()) == MODEL_SHA,
        "Model SHA-256 mismatch; expected the pinned Kim Vocal 2 ONNX graph"
    );
    Ok(())
}

pub fn download(path: &Path) -> Result<()> {
    if path.exists() {
        verify(path)?;
        eprintln!("Model already cached and verified");
        return Ok(());
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(1800))
        .build()?;
    let mut response = client.get(MODEL_URL).send()?.error_for_status()?;
    let mut buf = vec![0; 1024 * 1024];
    let mut bytes = 0u64;
    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        tmp.write_all(&buf[..n])?;
        bytes += n as u64;
        if bytes / (64 * 1024 * 1024) != (bytes - n as u64) / (64 * 1024 * 1024) {
            eprintln!("Downloaded {} MiB", bytes / 1024 / 1024);
        }
    }
    tmp.flush()?;
    verify(tmp.path())?;
    tmp.persist_noclobber(path)?;
    eprintln!("Saved verified model: {}", path.display());
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Device {
    Auto,
    Cpu,
    Cuda,
    Coreml,
    Directml,
}
impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Coreml => "coreml",
            Self::Directml => "directml",
        }
    }
}

pub fn init(runtime: Option<&Path>) -> Result<()> {
    let path = runtime.map(|p| p.to_path_buf())
        .or_else(||std::env::var_os("ORT_DYLIB_PATH").map(std::path::PathBuf::from))
        .context("ONNX Runtime not configured: pass --runtime /path/to/libonnxruntime or set ORT_DYLIB_PATH (see scripts/install-runtime.sh)")?;
    ensure!(
        path.is_file(),
        "Runtime library not found: {}",
        path.display()
    );
    ort::init_from(path.to_string_lossy())
        .with_telemetry(false)
        .commit()?;
    Ok(())
}

pub fn available() -> Vec<(&'static str, bool)> {
    vec![
        ("cpu", true),
        (
            "cuda",
            CUDAExecutionProvider::default()
                .is_available()
                .unwrap_or(false),
        ),
        (
            "coreml",
            CoreMLExecutionProvider::default()
                .is_available()
                .unwrap_or(false),
        ),
        (
            "directml",
            DirectMLExecutionProvider::default()
                .is_available()
                .unwrap_or(false),
        ),
    ]
}

/// Which Apple compute units Core ML may use for the nodes assigned to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum CoreMlUnits {
    /// CPU + GPU (default).
    Gpu,
    /// CPU + GPU + Neural Engine.
    All,
    /// CPU + Neural Engine.
    Ane,
    /// CPU only (for comparison).
    Cpu,
}
impl From<CoreMlUnits> for CoreMLComputeUnits {
    fn from(u: CoreMlUnits) -> Self {
        match u {
            CoreMlUnits::Gpu => Self::CPUAndGPU,
            CoreMlUnits::All => Self::All,
            CoreMlUnits::Ane => Self::CPUAndNeuralEngine,
            CoreMlUnits::Cpu => Self::CPUOnly,
        }
    }
}

pub struct CoreMlOptions {
    pub units: CoreMlUnits,
    /// Holds the Core ML-compatible graph and, unless disabled, the compiled-model cache.
    pub dir: std::path::PathBuf,
    pub cache: bool,
}

/// Bump when the rewrite changes; it is part of the derived-model and cache key.
const COREML_REWRITE: &str = "l2v1";
/// SHA-256 of the derived graph produced by `onnx_rewrite` from the pinned model.
pub const COREML_MODEL_SHA: &str =
    "f952dd64aee566e92b013d23a0dcb258201c11e70d0955e4a604ad83dd5a2871";

fn sha256_file(path: &Path) -> Result<String> {
    let mut reader = File::open(path)?;
    let mut hash = Sha256::new();
    std::io::copy(&mut reader, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Derive (once) the Core ML-compatible graph from the verified pinned model.
/// Returns the derived model path and the compiled-model cache directory.
fn coreml_model(
    original: &Path,
    opts: &CoreMlOptions,
) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let key = format!("{}{}", &MODEL_SHA[..16], COREML_REWRITE);
    let dir = opts.dir.join(&key);
    let derived = dir.join("model.onnx");
    let cache = dir.join(format!("{:?}", opts.units).to_lowercase());
    if derived.is_file() && sha256_file(&derived)? == COREML_MODEL_SHA {
        return Ok((derived, cache));
    }
    eprintln!("Preparing Core ML graph (ReduceL2 -> Sqrt(ReduceSum(x*x)))");
    let bytes = std::fs::read(original)?;
    let (out, count) = crate::onnx_rewrite::rewrite_reduce_l2(&bytes, &key)?;
    drop(bytes);
    let sha = format!("{:x}", Sha256::digest(&out));
    ensure!(
        sha == COREML_MODEL_SHA,
        "Derived Core ML graph SHA-256 mismatch ({sha}, {count} nodes rewritten)"
    );
    std::fs::create_dir_all(&dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    tmp.write_all(&out)?;
    tmp.flush()?;
    tmp.persist(&derived)?;
    Ok((derived, cache))
}

pub fn session(
    path: &Path,
    requested: Device,
    threads: usize,
    gpu_id: i32,
    strict: bool,
    profile: &Path,
    coreml: &CoreMlOptions,
) -> Result<(Session, Device)> {
    let device = if requested == Device::Auto {
        let a = available();
        if a[1].1 {
            Device::Cuda
        } else if cfg!(target_os = "macos") && a[2].1 {
            Device::Coreml
        } else if cfg!(target_os = "windows") && a[3].1 {
            Device::Directml
        } else {
            Device::Cpu
        }
    } else {
        requested
    };
    ensure!(
        !strict || device != Device::Cpu,
        "--strict-gpu needs an available GPU provider"
    );
    if device != Device::Cpu {
        ensure!(
            available()
                .iter()
                .any(|(name, ok)| *name == device.label() && *ok),
            "{} is unavailable in this ONNX Runtime build. Install the matching GPU runtime or explicitly select --device cpu",
            device.label()
        );
    }
    let mut model_path = path.to_path_buf();
    let mut builder = Session::builder()?
        .with_intra_threads(threads)?
        .with_optimization_level(GraphOptimizationLevel::Level1)?
        .with_memory_pattern(false)?
        .with_profiling(profile)?;
    builder = match device {
        Device::Cuda => builder.with_execution_providers([CUDAExecutionProvider::default()
            .with_device_id(gpu_id)
            .with_tf32(false)
            .build()
            .error_on_failure()])?,
        Device::Coreml => {
            let (derived, cache) = coreml_model(path, coreml)?;
            model_path = derived;
            let mut ep = CoreMLExecutionProvider::default()
                .with_compute_units(coreml.units.into())
                .with_model_format(CoreMLModelFormat::MLProgram)
                .with_static_input_shapes(true);
            if coreml.cache {
                // Keyed by COREML_CACHE_KEY in the derived graph; one directory per compute-unit setting.
                std::fs::create_dir_all(&cache)?;
                ep = ep.with_model_cache_dir(cache.display());
            } else {
                eprintln!("Core ML cache disabled: the graph is compiled on every run (slow)");
            }
            builder.with_execution_providers([ep.build().error_on_failure()])?
        }
        Device::Directml => builder
            .with_memory_pattern(false)?
            .with_parallel_execution(false)?
            .with_execution_providers([DirectMLExecutionProvider::default()
                .with_device_id(gpu_id)
                .build()
                .error_on_failure()])?,
        _ => builder.with_execution_providers([CPUExecutionProvider::default()
            .with_arena_allocator(false)
            .build()])?,
    };
    if strict {
        builder = builder.with_config_entry("session.disable_cpu_ep_fallback", "1")?;
    }
    eprintln!(
        "Requested {}, selected {} (GPU execution is checked from the runtime profile)",
        requested.label(),
        device.label()
    );
    let session = builder
        .commit_from_file(&model_path)
        .context("Load ONNX model / register execution provider")?;
    eprintln!("Model loaded");
    Ok((session, device))
}

pub fn infer(session: &mut Session, spec: Vec<f32>) -> Result<Vec<f32>> {
    let mut planar = vec![0.0f32; spec.len()];
    for f in 0..BINS {
        for c in 0..2 {
            for t in 0..FRAMES {
                for ri in 0..2 {
                    planar[((c * 2 + ri) * BINS + f) * FRAMES + t] =
                        spec[((f * 2 + c) * FRAMES + t) * 2 + ri];
                }
            }
        }
    }
    let tensor = Tensor::from_array(([1usize, 4, BINS, FRAMES], planar))?;
    let outputs = session.run(ort::inputs!["mix_spec"=>tensor])?;
    let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 4, BINS as i64, FRAMES as i64],
        "Unexpected spectrum shape: {shape:?}"
    );
    let mut result = vec![0.0f32; spec.len()];
    for f in 0..BINS {
        for c in 0..2 {
            for t in 0..FRAMES {
                for ri in 0..2 {
                    result[((f * 2 + c) * FRAMES + t) * 2 + ri] =
                        values[((c * 2 + ri) * BINS + f) * FRAMES + t];
                }
            }
        }
    }
    Ok(result)
}
