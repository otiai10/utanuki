use crate::{
    Reporter,
    dsp::{BINS, Geometry},
};
use anyhow::{Context, Result, ensure};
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
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

/// How a model's ONNX graph(s) are laid out on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One file: `mix_spec` [1, 4, 1025, frames] -> `stems_spec` (same shape).
    Single {
        /// SHA-256 of the Core ML graph derived by `onnx_rewrite` from this graph.
        coreml_sha: &'static str,
    },
    /// A directory written by `scripts/convert-leapxe.py`: `pre.onnx`, `time_NN.onnx` and
    /// `freq_NN.onnx` for each layer, `post.onnx`, and `manifest.txt` with their SHA-256s.
    /// Each transformer graph takes a fixed batch of rows, which bounds peak memory.
    Split { layers: usize },
}

/// A pinned spectrum-to-spectrum model.
pub struct Spec {
    pub name: &'static str,
    /// Where the graph comes from: a pinned download, or a local conversion.
    pub url: Option<&'static str>,
    pub how_to_get: &'static str,
    /// SHA-256 of the file (Single) or of `manifest.txt` (Split).
    pub sha: &'static str,
    pub layout: Layout,
    pub geometry: Geometry,
}

pub const KIM: Spec = Spec {
    name: "Kim Vocal 2",
    url: Some(
        "https://huggingface.co/audiojs/mel-roformer/resolve/c1aba02c00a0bee852d6754fe6ede8164f90a4b3/mel-roformer.fp16.onnx",
    ),
    how_to_get: "run `utanuki setup` to download it (or `utanuki download-model --output <path>` for another location)",
    sha: "adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef",
    layout: Layout::Single {
        coreml_sha: "f952dd64aee566e92b013d23a0dcb258201c11e70d0955e4a604ad83dd5a2871",
    },
    geometry: Geometry {
        chunk: 352800,
        hop: 441,
    },
};

/// unwa BS-RoFormer Leap Xe (vocals). Its weights state no license, so utanuki does not download or
/// redistribute it; convert it locally with `scripts/convert-leapxe.py` (see VALIDATION.md).
pub const LEAPXE: Spec = Spec {
    name: "BS-RoFormer Leap Xe",
    url: None,
    how_to_get: "convert it locally with scripts/convert-leapxe.py",
    sha: "f161bfdc6f5312e73dea4bca252a7a7a3f05979d60ccaf89f7748e4c3449acba",
    layout: Layout::Split { layers: 16 },
    geometry: Geometry {
        chunk: 881559,
        hop: 512,
    },
};

fn split_names(layers: usize) -> Vec<String> {
    let mut names = vec!["pre.onnx".to_string()];
    for i in 0..layers {
        names.push(format!("time_{i:02}.onnx"));
        names.push(format!("freq_{i:02}.onnx"));
    }
    names.push("post.onnx".into());
    names
}

pub fn verify(spec: &Spec, path: &Path) -> Result<()> {
    let open_hint = || {
        format!(
            "Open {} model {}; {}",
            spec.name,
            path.display(),
            spec.how_to_get
        )
    };
    match spec.layout {
        Layout::Single { .. } => {
            let sha = sha256_file(path).with_context(open_hint)?;
            ensure!(
                sha == spec.sha,
                "{} SHA-256 mismatch for {}; expected the pinned ONNX graph; {}",
                spec.name,
                path.display(),
                spec.how_to_get
            );
        }
        Layout::Split { layers } => {
            let manifest = std::fs::read(path.join("manifest.txt")).with_context(open_hint)?;
            ensure!(
                format!("{:x}", Sha256::digest(&manifest)) == spec.sha,
                "{} manifest SHA-256 mismatch in {}; expected the pinned conversion",
                spec.name,
                path.display()
            );
            let manifest = String::from_utf8(manifest)?;
            let entries: Vec<(&str, &str)> = manifest
                .lines()
                .map(|l| l.split_once("  ").context("Malformed manifest line"))
                .collect::<Result<_>>()?;
            let names: Vec<&str> = entries.iter().map(|(_, n)| *n).collect();
            ensure!(
                names == split_names(layers),
                "Unexpected files in {} manifest",
                spec.name
            );
            for (sha, name) in entries {
                ensure!(
                    sha256_file(&path.join(name))? == sha,
                    "{} SHA-256 mismatch for {}",
                    spec.name,
                    path.join(name).display()
                );
            }
        }
    }
    Ok(())
}

pub fn download(spec: &Spec, path: &Path, reporter: &dyn Reporter) -> Result<()> {
    let url = spec
        .url
        .with_context(|| format!("{} is not downloadable; {}", spec.name, spec.how_to_get))?;
    if path.exists() {
        reporter.busy(&format!("Verifying {}", spec.name));
        let verified = verify(spec, path);
        reporter.idle();
        if verified.is_ok() {
            reporter.log("Model already cached and verified");
            return Ok(());
        }
        // Keep the bad file until a verified copy replaces it, so a failed download leaves
        // things no worse than before.
        reporter.log(&format!(
            "{} at {} failed verification; downloading it again",
            spec.name,
            path.display()
        ));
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
    let total = response.content_length();
    let mut buf = vec![0; 1024 * 1024];
    let mut bytes = 0u64;
    reporter.download(spec.name, 0, total);
    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        tmp.write_all(&buf[..n])?;
        bytes += n as u64;
        reporter.download(spec.name, bytes, total);
    }
    tmp.flush()?;
    reporter.busy(&format!("Verifying {}", spec.name));
    let verified = verify(spec, tmp.path());
    reporter.idle();
    verified?;
    tmp.persist(path)?;
    reporter.log(&format!("Saved verified model: {}", path.display()));
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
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
    let path = runtime
        .map(|p| p.to_path_buf())
        .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
        .or_else(|| {
            let dir = crate::paths::runtime_dir().ok()?;
            crate::runtime::installed(&dir).map(|(library, _)| library)
        })
        .context(
            "ONNX Runtime not found: run `utanuki setup`, or pass --runtime /path/to/libonnxruntime or set ORT_DYLIB_PATH",
        )?;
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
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
    pub dir: PathBuf,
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

/// Derive (once) the Core ML-compatible graph from a verified single-file model.
/// Returns the derived model path and the compiled-model cache directory.
fn coreml_model(
    spec: &Spec,
    coreml_sha: &str,
    original: &Path,
    opts: &CoreMlOptions,
    reporter: &dyn Reporter,
) -> Result<(PathBuf, PathBuf)> {
    let key = format!("{}{}", &spec.sha[..16], COREML_REWRITE);
    let dir = opts.dir.join(&key);
    let derived = dir.join("model.onnx");
    let cache = dir.join(format!("{:?}", opts.units).to_lowercase());
    if derived.is_file() && sha256_file(&derived)? == coreml_sha {
        return Ok((derived, cache));
    }
    reporter.log(&format!(
        "Preparing Core ML graph for {} (ReduceL2 -> Sqrt(ReduceSum(x*x)))",
        spec.name
    ));
    let bytes = std::fs::read(original)?;
    let (out, count) = crate::onnx_rewrite::rewrite_reduce_l2(&bytes, &key)?;
    drop(bytes);
    let sha = format!("{:x}", Sha256::digest(&out));
    ensure!(
        sha == coreml_sha,
        "Derived Core ML graph SHA-256 mismatch ({sha}, {count} nodes rewritten)"
    );
    std::fs::create_dir_all(&dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    tmp.write_all(&out)?;
    tmp.flush()?;
    tmp.persist(&derived)?;
    Ok((derived, cache))
}

pub struct RunOptions<'a> {
    pub requested: Device,
    pub threads: usize,
    pub gpu_id: i32,
    pub strict: bool,
    /// Directory for runtime traces (one per session).
    pub profile_dir: &'a Path,
    /// Keep the trace files in `profile_dir` instead of deleting them after reading.
    pub keep_traces: bool,
    pub coreml: &'a CoreMlOptions,
    /// Receives status lines and one [`Reporter::step`] per graph run.
    pub reporter: &'a dyn Reporter,
}

fn select_device(requested: Device, strict: bool) -> Result<Device> {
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
    Ok(device)
}

/// Provider statistics read from runtime traces.
#[derive(Default)]
pub struct Trace {
    pub provider_us: BTreeMap<String, f64>,
    pub provider_nodes: BTreeMap<String, u64>,
}
impl Trace {
    fn add(&mut self, path: &Path) -> Result<()> {
        let events: serde_json::Value = serde_json::from_reader(File::open(path)?)?;
        for event in events.as_array().context("Invalid runtime trace")? {
            if let Some(provider) = event.pointer("/args/provider").and_then(|v| v.as_str()) {
                *self.provider_us.entry(provider.into()).or_default() +=
                    event["dur"].as_f64().unwrap_or(0.0);
                *self.provider_nodes.entry(provider.into()).or_default() += 1;
            }
        }
        Ok(())
    }
}

enum Graphs {
    Single(Session),
    Split {
        dir: PathBuf,
        layers: usize,
        /// Kept loaded on CPU/CUDA/DirectML. On Core ML each graph is loaded from the compiled cache
        /// only while it runs: a loaded Core ML model keeps its working buffers, and holding all 34
        /// at once exhausted memory.
        loaded: Option<BTreeMap<String, Session>>,
    },
}

/// A model ready to turn mixture spectra into vocal spectra on one execution provider.
pub struct Runner<'a> {
    pub spec: &'static Spec,
    pub device: Device,
    opts: RunOptions<'a>,
    model_path: PathBuf,
    coreml_cache: Option<PathBuf>,
    graphs: Option<Graphs>,
    sessions_opened: usize,
    trace: Trace,
}

impl<'a> Runner<'a> {
    pub fn new(spec: &'static Spec, path: &Path, opts: RunOptions<'a>) -> Result<Self> {
        let device = select_device(opts.requested, opts.strict)?;
        let mut model_path = path.to_path_buf();
        let mut coreml_cache = None;
        if device == Device::Coreml {
            match spec.layout {
                Layout::Single { coreml_sha } => {
                    let (derived, cache) =
                        coreml_model(spec, coreml_sha, path, opts.coreml, opts.reporter)?;
                    model_path = derived;
                    coreml_cache = Some(cache);
                }
                // The converter writes the cache keys; the directory is per conversion.
                Layout::Split { .. } => {
                    coreml_cache = Some(
                        opts.coreml
                            .dir
                            .join(format!("{}split", &spec.sha[..16]))
                            .join(format!("{:?}", opts.coreml.units).to_lowercase()),
                    );
                }
            }
        }
        opts.reporter.log(&format!(
            "{}: requested {}, selected {} (GPU execution is checked from the runtime profile)",
            spec.name,
            opts.requested.label(),
            device.label()
        ));
        let mut runner = Self {
            spec,
            device,
            opts,
            model_path,
            coreml_cache,
            graphs: None,
            sessions_opened: 0,
            trace: Trace::default(),
        };
        runner.graphs = Some(match spec.layout {
            Layout::Single { .. } => Graphs::Single(runner.open(&runner.model_path.clone())?),
            Layout::Split { layers } => {
                let loaded = if device == Device::Coreml {
                    None
                } else {
                    let mut map = BTreeMap::new();
                    for name in split_names(layers) {
                        let s = runner.open(&runner.model_path.join(&name))?;
                        map.insert(name, s);
                    }
                    Some(map)
                };
                Graphs::Split {
                    dir: runner.model_path.clone(),
                    layers,
                    loaded,
                }
            }
        });
        Ok(runner)
    }

    fn open(&mut self, model: &Path) -> Result<Session> {
        let opts = &self.opts;
        let profile = opts.profile_dir.join(format!("s{}", self.sessions_opened));
        self.sessions_opened += 1;
        let mut builder = Session::builder()?
            .with_intra_threads(opts.threads)?
            .with_optimization_level(GraphOptimizationLevel::Level1)?
            .with_memory_pattern(false)?
            .with_profiling(&profile)?;
        builder = match self.device {
            Device::Cuda => builder.with_execution_providers([CUDAExecutionProvider::default()
                .with_device_id(opts.gpu_id)
                .with_tf32(false)
                .build()
                .error_on_failure()])?,
            Device::Coreml => {
                let mut ep = CoreMLExecutionProvider::default()
                    .with_compute_units(opts.coreml.units.into())
                    .with_model_format(CoreMLModelFormat::MLProgram)
                    .with_static_input_shapes(true);
                match (&self.coreml_cache, opts.coreml.cache) {
                    (Some(cache), true) => {
                        // Keyed by COREML_CACHE_KEY in each graph; one directory per compute-unit setting.
                        std::fs::create_dir_all(cache)?;
                        ep = ep.with_model_cache_dir(cache.display());
                    }
                    _ => opts
                        .reporter
                        .log("Core ML cache disabled: the graph is compiled on every load (slow)"),
                }
                builder.with_execution_providers([ep.build().error_on_failure()])?
            }
            Device::Directml => builder
                .with_parallel_execution(false)?
                .with_execution_providers([DirectMLExecutionProvider::default()
                    .with_device_id(opts.gpu_id)
                    .build()
                    .error_on_failure()])?,
            _ => builder.with_execution_providers([CPUExecutionProvider::default()
                .with_arena_allocator(false)
                .build()])?,
        };
        if opts.strict {
            builder = builder.with_config_entry("session.disable_cpu_ep_fallback", "1")?;
        }
        builder
            .commit_from_file(model)
            .with_context(|| format!("Load {} / register execution provider", model.display()))
    }

    fn close(&mut self, mut session: Session) -> Result<()> {
        let trace = session.end_profiling()?;
        drop(session);
        self.trace.add(Path::new(&trace))?;
        if !self.opts.keep_traces {
            std::fs::remove_file(&trace)?;
        }
        Ok(())
    }

    /// Run `f` with the named split graph, loading it just for this call when graphs are not kept.
    fn with_graph<T>(
        &mut self,
        name: &str,
        f: impl FnOnce(&mut Session) -> Result<T>,
    ) -> Result<T> {
        let Some(Graphs::Split { dir, loaded, .. }) = self.graphs.as_mut() else {
            unreachable!()
        };
        let result = if let Some(map) = loaded {
            f(map.get_mut(name).context("Missing split graph")?)
        } else {
            let path = dir.join(name);
            let mut session = self.open(&path)?;
            let result = f(&mut session);
            self.close(session)?;
            result
        };
        self.opts.reporter.step();
        result
    }

    /// Graph runs per chunk (the unit of [`Reporter::step`]).
    pub fn steps_per_chunk(&self) -> usize {
        match self.spec.layout {
            Layout::Single { .. } => 1,
            Layout::Split { layers } => 2 * layers + 2,
        }
    }

    /// Spectrum in utanuki's interleaved layout -> vocal spectrum in the same layout.
    pub fn infer(&mut self, spec: Vec<f32>) -> Result<Vec<f32>> {
        let geometry = self.spec.geometry;
        let frames = geometry.frames();
        ensure!(
            spec.len() == geometry.spec_len(),
            "Unexpected spectrum size"
        );
        let planar = to_planar(&spec, frames);
        let shape = [1usize, 4, BINS, frames];
        let out = match self.graphs.as_mut().context("Runner closed")? {
            Graphs::Single(session) => {
                let outputs = session
                    .run(ort::inputs!["mix_spec" => Tensor::from_array((shape, planar))?])?;
                let (s, values) = outputs[0].try_extract_tensor::<f32>()?;
                ensure!(
                    s[..] == [1, 4, BINS as i64, frames as i64],
                    "Unexpected spectrum shape: {s:?}"
                );
                values.to_vec()
            }
            Graphs::Split { layers, .. } => {
                let layers = *layers;
                let mut dims = [0usize; 2];
                let mut x = self.with_graph("pre.onnx", |s| {
                    let outputs = s.run(
                        ort::inputs!["mix_spec" => Tensor::from_array((shape, planar.clone()))?],
                    )?;
                    let (xs, values) = outputs[0].try_extract_tensor::<f32>()?;
                    ensure!(
                        xs.len() == 3 && xs[0] == frames as i64,
                        "Unexpected embedding shape: {xs:?}"
                    );
                    dims = [xs[1] as usize, xs[2] as usize];
                    Ok(values.to_vec())
                })?;
                let [bands, dim] = dims;
                for i in 0..layers {
                    // Attention over time for each band: rows are bands, [F, T, D].
                    let mut by_band = transpose01(&x, frames, bands, dim);
                    self.with_graph(&format!("time_{i:02}.onnx"), |s| {
                        run_rows(s, &mut by_band, frames, dim)
                    })?;
                    x = transpose01(&by_band, bands, frames, dim);
                    // Attention over bands for each frame: rows are frames, [T, F, D].
                    self.with_graph(&format!("freq_{i:02}.onnx"), |s| {
                        run_rows(s, &mut x, bands, dim)
                    })?;
                }
                self.with_graph("post.onnx", |s| {
                    let outputs = s.run(ort::inputs![
                        "x" => Tensor::from_array(([frames, bands, dim], x))?,
                        "mix_spec" => Tensor::from_array((shape, planar))?
                    ])?;
                    let (os, values) = outputs[0].try_extract_tensor::<f32>()?;
                    ensure!(
                        os[..] == [1, 4, BINS as i64, frames as i64],
                        "Unexpected spectrum shape: {os:?}"
                    );
                    Ok(values.to_vec())
                })?
            }
        };
        if let Layout::Single { .. } = self.spec.layout {
            self.opts.reporter.step();
        }
        Ok(from_planar(&out, frames))
    }

    /// Release the graphs and return provider statistics for the whole run.
    pub fn finish(mut self) -> Result<Trace> {
        match self.graphs.take() {
            Some(Graphs::Single(s)) => self.close(s)?,
            Some(Graphs::Split {
                loaded: Some(map), ..
            }) => {
                for (_, s) in map {
                    self.close(s)?;
                }
            }
            _ => {}
        }
        Ok(self.trace)
    }
}

/// Run every row of `data` ([rows, seq, dim]) through a graph with a fixed batch, zero-padding
/// the last batch. Rows are independent, so the padding does not affect real rows.
fn run_rows(session: &mut Session, data: &mut [f32], seq: usize, dim: usize) -> Result<()> {
    let shape = session.inputs[0]
        .input_type
        .tensor_shape()
        .context("Graph input is not a tensor")?;
    ensure!(
        shape.len() == 3 && shape[0] > 0 && shape[1] == seq as i64 && shape[2] == dim as i64,
        "Unexpected graph input shape {shape:?}"
    );
    let batch = shape[0] as usize;
    let row = seq * dim;
    let rows = data.len() / row;
    let mut buffer = vec![0.0f32; batch * row];
    for start in (0..rows).step_by(batch) {
        let n = batch.min(rows - start);
        buffer[..n * row].copy_from_slice(&data[start * row..(start + n) * row]);
        buffer[n * row..].fill(0.0);
        let outputs = session
            .run(ort::inputs!["x" => Tensor::from_array(([batch, seq, dim], buffer.clone()))?])?;
        let (_, values) = outputs[0].try_extract_tensor::<f32>()?;
        ensure!(values.len() == buffer.len(), "Unexpected graph output size");
        data[start * row..(start + n) * row].copy_from_slice(&values[..n * row]);
    }
    Ok(())
}

/// [a, b, d] -> [b, a, d]
fn transpose01(x: &[f32], a: usize, b: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for i in 0..a {
        for j in 0..b {
            out[(j * a + i) * d..(j * a + i + 1) * d]
                .copy_from_slice(&x[(i * b + j) * d..(i * b + j + 1) * d]);
        }
    }
    out
}

/// utanuki's interleaved spectrum [freq, channel, frame, re/im] -> model layout [1, 4, freq, frame].
fn to_planar(spec: &[f32], frames: usize) -> Vec<f32> {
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
    planar
}

fn from_planar(values: &[f32], frames: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; values.len()];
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
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    #[test]
    fn transpose_and_layout_round_trip() {
        let x: Vec<f32> = (0..2 * 3 * 4).map(|v| v as f32).collect();
        let t = transpose01(&x, 2, 3, 4);
        assert_eq!(&t[4..8], &x[12..16]);
        assert_eq!(transpose01(&t, 3, 2, 4), x);
        let frames = 3;
        let spec: Vec<f32> = (0..BINS * 2 * frames * 2).map(|v| v as f32).collect();
        assert_eq!(from_planar(&to_planar(&spec, frames), frames), spec);
    }

    /// A one-file HTTP server on 127.0.0.1 that answers every request with `status` and `body`,
    /// and counts the requests.
    fn serve(status: u16, body: &'static [u8]) -> (&'static str, Arc<AtomicUsize>) {
        use std::{io::BufRead, net::TcpListener};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.onnx", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).is_ok_and(|n| n > 2) {
                    line.clear();
                }
                counter.fetch_add(1, Ordering::SeqCst);
                let head = format!(
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body);
            }
        });
        (Box::leak(url.into_boxed_str()), hits)
    }

    /// A downloadable single-file model whose pinned SHA-256 is that of `good`.
    fn spec(url: &'static str, good: &[u8]) -> Spec {
        let sha = format!("{:x}", Sha256::digest(good));
        Spec {
            url: Some(url),
            sha: Box::leak(sha.into_boxed_str()),
            ..KIM
        }
    }

    const GOOD: &[u8] = b"the pinned weights";

    #[test]
    fn download_replaces_a_corrupt_model() {
        let (url, hits) = serve(200, GOOD);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, b"corrupt").unwrap();
        download(&spec(url, GOOD), &path, &()).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), GOOD);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn failed_redownload_leaves_the_corrupt_model_in_place() {
        for (status, body) in [(500, GOOD), (200, &b"also wrong"[..])] {
            let (url, _) = serve(status, body);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("model.onnx");
            std::fs::write(&path, b"corrupt").unwrap();
            assert!(download(&spec(url, GOOD), &path, &()).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), b"corrupt");
        }
    }

    #[test]
    fn a_verified_model_is_not_downloaded_again() {
        let (url, hits) = serve(200, GOOD);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, GOOD).unwrap();
        download(&spec(url, GOOD), &path, &()).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn split_manifest_names() {
        let n = split_names(2);
        assert_eq!(
            n,
            [
                "pre.onnx",
                "time_00.onnx",
                "freq_00.onnx",
                "time_01.onnx",
                "freq_01.onnx",
                "post.onnx"
            ]
        );
    }
}
