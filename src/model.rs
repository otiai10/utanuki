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

pub fn session(
    path: &Path,
    requested: Device,
    threads: usize,
    gpu_id: i32,
    strict: bool,
    profile: &Path,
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
        Device::Coreml => builder.with_execution_providers([CoreMLExecutionProvider::default()
            .with_compute_units(CoreMLComputeUnits::CPUAndGPU)
            .with_model_format(CoreMLModelFormat::MLProgram)
            .with_static_input_shapes(true)
            .build()
            .error_on_failure()])?,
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
        .commit_from_file(path)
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
