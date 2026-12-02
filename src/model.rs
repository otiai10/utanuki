use crate::dsp::{BINS, Geometry};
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

/// A pinned spectrum-to-spectrum ONNX graph (input `mix_spec`, output `stems_spec`, [1, 4, 1025, frames]).
pub struct Spec {
    pub name: &'static str,
    /// Where the graph comes from: a pinned download, or a local conversion.
    pub url: Option<&'static str>,
    pub how_to_get: &'static str,
    pub sha: &'static str,
    /// SHA-256 of the Core ML graph derived by `onnx_rewrite` from this graph.
    pub coreml_sha: &'static str,
    pub geometry: Geometry,
    /// Whether the graph is known to run on Core ML within reasonable memory.
    pub coreml_ok: bool,
}

pub const KIM: Spec = Spec {
    name: "Kim Vocal 2",
    url: Some(
        "https://huggingface.co/audiojs/mel-roformer/resolve/c1aba02c00a0bee852d6754fe6ede8164f90a4b3/mel-roformer.fp16.onnx",
    ),
    how_to_get: "run `yavi download-model` first",
    sha: "adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef",
    coreml_sha: "f952dd64aee566e92b013d23a0dcb258201c11e70d0955e4a604ad83dd5a2871",
    geometry: Geometry { chunk: 352800, hop: 441 },
    coreml_ok: true,
};

/// unwa BS-RoFormer Leap Xe (vocals). Its weights state no license, so YAVI does not download or
/// redistribute it; convert it locally with `scripts/convert-leapxe.py` (see VALIDATION.md).
pub const LEAPXE: Spec = Spec {
    name: "BS-RoFormer Leap Xe",
    url: None,
    how_to_get: "convert it locally with scripts/convert-leapxe.py",
    sha: LEAPXE_SHA,
    coreml_sha: LEAPXE_COREML_SHA,
    geometry: Geometry { chunk: 881559, hop: 512 },
    // The single-graph conversion exhausted memory on Core ML (Mac shut down); run it on CPU.
    coreml_ok: false,
};
const LEAPXE_SHA: &str = "fc6957eafe807ddeab48ec9a7d91c42f74ee3094d30f8a16b01718e1cd073a8d";
const LEAPXE_COREML_SHA: &str =
    "10c3a4a2cdbae953a4ff42c0317e2adb56a25aa44b4e3fa64d3ebacd9a3518d4";

pub fn verify(spec: &Spec, path: &Path) -> Result<()> {
    let mut reader = File::open(path).with_context(|| {
        format!("Open {} model {}; {}", spec.name, path.display(), spec.how_to_get)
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
        format!("{:x}", hash.finalize()) == spec.sha,
        "{} SHA-256 mismatch for {}; expected the pinned ONNX graph",
        spec.name,
        path.display()
    );
    Ok(())
}

pub fn download(spec: &Spec, path: &Path) -> Result<()> {
    let url = spec
        .url
        .with_context(|| format!("{} is not downloadable; {}", spec.name, spec.how_to_get))?;
    if path.exists() {
        verify(spec, path)?;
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
    let mut response = client.get(url).send()?.error_for_status()?;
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
    verify(spec, tmp.path())?;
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

fn sha256_file(path: &Path) -> Result<String> {
    let mut reader = File::open(path)?;
    let mut hash = Sha256::new();
    std::io::copy(&mut reader, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Derive (once) the Core ML-compatible graph from the verified pinned model.
/// Returns the derived model path and the compiled-model cache directory.
fn coreml_model(
    spec: &Spec,
    original: &Path,
    opts: &CoreMlOptions,
) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let key = format!("{}{}", &spec.sha[..16], COREML_REWRITE);
    let dir = opts.dir.join(&key);
    let derived = dir.join("model.onnx");
    let cache = dir.join(format!("{:?}", opts.units).to_lowercase());
    if derived.is_file() && sha256_file(&derived)? == spec.coreml_sha {
        return Ok((derived, cache));
    }
    eprintln!("Preparing Core ML graph for {} (ReduceL2 -> Sqrt(ReduceSum(x*x)), cache key)", spec.name);
    let bytes = std::fs::read(original)?;
    let (out, count) = crate::onnx_rewrite::rewrite_reduce_l2(&bytes, &key)?;
    drop(bytes);
    let sha = format!("{:x}", Sha256::digest(&out));
    ensure!(
        sha == spec.coreml_sha,
        "Derived Core ML graph SHA-256 mismatch ({sha}, {count} nodes rewritten)"
    );
    std::fs::create_dir_all(&dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    tmp.write_all(&out)?;
    tmp.flush()?;
    tmp.persist(&derived)?;
    Ok((derived, cache))
}

#[allow(clippy::too_many_arguments)]
pub fn session(
    spec: &Spec,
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
    let device = if device == Device::Coreml && !spec.coreml_ok {
        ensure!(!strict, "{} cannot run on Core ML; drop --strict-gpu", spec.name);
        eprintln!("{} is not run on Core ML (memory); using CPU for this model", spec.name);
        Device::Cpu
    } else {
        device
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
            let (derived, cache) = coreml_model(spec, path, coreml)?;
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
        "{}: requested {}, selected {} (GPU execution is checked from the runtime profile)",
        spec.name,
        requested.label(),
        device.label()
    );
    let session = builder
        .commit_from_file(&model_path)
        .context("Load ONNX model / register execution provider")?;
    eprintln!("Model loaded");
    Ok((session, device))
}

pub fn infer(session: &mut Session, geometry: Geometry, spec: Vec<f32>) -> Result<Vec<f32>> {
    let frames = geometry.frames();
    ensure!(spec.len() == geometry.spec_len(), "Unexpected spectrum size");
    let mut planar = vec![0.0f32; spec.len()];
    for f in 0..BINS {
        for c in 0..2 {
            for t in 0..frames {
                for ri in 0..2 {
                    planar[((c * 2 + ri) * BINS + f) * frames + t] =
                        spec[((f * 2 + c) * frames + t) * 2 + ri];
                }
            }
        }
    }
    let tensor = Tensor::from_array(([1usize, 4, BINS, frames], planar))?;
    let outputs = session.run(ort::inputs!["mix_spec"=>tensor])?;
    let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 4, BINS as i64, frames as i64],
        "Unexpected spectrum shape: {shape:?}"
    );
    let mut result = vec![0.0f32; spec.len()];
    for f in 0..BINS {
        for c in 0..2 {
            for t in 0..frames {
                for ri in 0..2 {
                    result[((f * 2 + c) * frames + t) * 2 + ri] =
                        values[((c * 2 + ri) * BINS + f) * frames + t];
                }
            }
        }
    }
    Ok(result)
}
