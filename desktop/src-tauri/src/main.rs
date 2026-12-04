//! utanuki's desktop app: the same engine as the `utanuki` command behind a window. Setup and
//! separation run on their own threads and stream [`Event`]s to the window; one job at a time,
//! because a separation takes several GB of memory and setup replaces the runtime it would use.

// No console window next to the app on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::{
    cell::Cell,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
use tauri::{Manager, State, ipc::Channel};
use utanuki_core::{
    Lang, Message, Preset, Reporter, describe,
    model::{self, CoreMlUnits, Device},
    paths, runtime,
};

/// What the engine is doing, as the window sees it.
#[derive(Clone, Serialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
enum Event {
    Log {
        message: String,
    },
    Busy {
        message: String,
    },
    Idle,
    Start {
        label: String,
        chunks: usize,
        steps_per_chunk: usize,
    },
    /// Graph runs done for the current model (throttled; see [`Window::step`]).
    Step {
        done: usize,
    },
    ChunkDone,
    Finish,
    Download {
        label: String,
        done: u64,
        total: Option<u64>,
    },
}

/// Forwards engine events to the window. `step` fires once per graph run (Leap Xe has 34 per
/// chunk), so it is sent at most every 100 ms; the other events are rare and sent as they come.
struct Window {
    channel: Channel<Event>,
    /// The window's language, for the status lines.
    lang: Lang,
    steps: Cell<usize>,
    sent: Cell<Option<Instant>>,
}

impl Window {
    fn new(channel: Channel<Event>, lang: Lang) -> Self {
        Self {
            channel,
            lang,
            steps: Cell::new(0),
            sent: Cell::new(None),
        }
    }
    fn send(&self, event: Event) {
        // A closed window is not an engine error; the run finishes either way.
        let _ = self.channel.send(event);
    }
    fn throttled(&self) -> bool {
        let now = Instant::now();
        if self
            .sent
            .get()
            .is_some_and(|t| now - t < Duration::from_millis(100))
        {
            return true;
        }
        self.sent.set(Some(now));
        false
    }
}

impl Reporter for Window {
    fn log(&self, msg: &Message) {
        self.send(Event::Log {
            message: msg.text(self.lang),
        });
    }
    fn busy(&self, msg: &Message) {
        self.send(Event::Busy {
            message: msg.text(self.lang),
        });
    }
    fn idle(&self) {
        self.send(Event::Idle);
    }
    fn start(&self, label: &str, chunks: usize, steps_per_chunk: usize) {
        self.steps.set(0);
        self.send(Event::Start {
            label: label.into(),
            chunks,
            steps_per_chunk,
        });
    }
    fn step(&self) {
        self.steps.set(self.steps.get() + 1);
        if !self.throttled() {
            self.send(Event::Step {
                done: self.steps.get(),
            });
        }
    }
    fn chunk_done(&self) {
        self.send(Event::Step {
            done: self.steps.get(),
        });
        self.send(Event::ChunkDone);
    }
    fn finish(&self) {
        self.send(Event::Finish);
    }
    fn download(&self, label: &str, done: u64, total: Option<u64>) {
        if total != Some(done) && done != 0 && self.throttled() {
            return;
        }
        self.send(Event::Download {
            label: label.into(),
            done,
            total,
        });
    }
}

#[derive(Default)]
struct App {
    /// A setup or a separation is running.
    busy: AtomicBool,
    /// The runtime has been loaded into this process; replacing it then needs a restart.
    runtime_loaded: AtomicBool,
}

/// Holds [`App::busy`] for one job and releases it when dropped, even if the job panics.
struct Job<'a>(&'a AtomicBool);

impl<'a> Job<'a> {
    fn claim(busy: &'a AtomicBool) -> Result<Self, String> {
        busy.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self(busy))
            .map_err(|_| "busy".to_string())
    }
}

impl Drop for Job<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Run `work` on its own thread (the downloads use blocking HTTP, which must not run on the async
/// runtime) and wait for it without blocking the window. An error is described in `lang`.
async fn on_thread<T: Send + 'static>(
    lang: Lang,
    work: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> Result<T, String> {
    let thread = std::thread::spawn(work);
    tauri::async_runtime::spawn_blocking(move || thread.join())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|_| "The engine stopped unexpectedly".to_string())?
        .map_err(|e| describe(&e, lang))
}

/// Where the app keeps its models. Unlike the command line, never the working directory's
/// `models/`: an app's working directory is arbitrary.
fn kim_model() -> anyhow::Result<PathBuf> {
    Ok(paths::models_dir()?.join("kim-vocal-2.onnx"))
}

fn leapxe_model() -> anyhow::Result<PathBuf> {
    Ok(paths::models_dir()?.join("leapxe"))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Status {
    data_dir: PathBuf,
    /// Backend of the installed runtime, if any.
    runtime: Option<String>,
    /// ONNX Runtime version recorded when it was installed.
    runtime_version: Option<String>,
    kim: bool,
    kim_path: PathBuf,
    leapxe: bool,
    leapxe_path: PathBuf,
    /// Bytes in the Core ML cache next to the Kim model.
    coreml_cache_bytes: u64,
    /// What `auto` installs on this platform.
    auto_backend: &'static str,
}

/// Total size of the files under `dir` (0 when it does not exist).
fn dir_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_bytes(&e.path()),
            _ => e.metadata().map(|m| m.len()).unwrap_or(0),
        })
        .sum()
}

// Commands that can fail with an engine message take the window's language, `lang`, and describe
// errors (and stream status lines) in it.

#[tauri::command]
fn status(lang: Lang) -> Result<Status, String> {
    let status = || -> anyhow::Result<Status> {
        let runtime_dir = paths::runtime_dir()?;
        let provenance: Option<serde_json::Value> =
            std::fs::read(runtime_dir.join("provenance.json"))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok());
        let kim = kim_model()?;
        let leapxe = leapxe_model()?;
        Ok(Status {
            data_dir: paths::data_dir()?,
            runtime: runtime::installed(&runtime_dir).map(|(_, backend)| backend),
            runtime_version: provenance.and_then(|p| p["version"].as_str().map(String::from)),
            kim: kim.is_file(),
            coreml_cache_bytes: dir_bytes(&kim.with_file_name("coreml")),
            kim_path: kim,
            leapxe: leapxe.is_dir(),
            leapxe_path: leapxe,
            auto_backend: runtime::auto_backend(),
        })
    };
    status().map_err(|e| describe(&e, lang))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SetupDone {
    /// The runtime was replaced after this process loaded the old one.
    needs_restart: bool,
}

#[tauri::command]
async fn setup(
    backend: String,
    lang: Lang,
    app: State<'_, App>,
    on_event: Channel<Event>,
) -> Result<SetupDone, String> {
    let _job = Job::claim(&app.busy)?;
    let backend = match backend.as_str() {
        "auto" => runtime::auto_backend().to_string(),
        _ => backend,
    };
    let downloaded = on_thread(lang, move || {
        let window = Window::new(on_event, lang);
        let (_, downloaded) = runtime::ensure(&backend, &paths::runtime_dir()?, &window)?;
        model::download(&model::KIM, &kim_model()?, &window)?;
        Ok(downloaded)
    })
    .await?;
    Ok(SetupDone {
        needs_restart: downloaded && app.runtime_loaded.load(Ordering::Acquire),
    })
}

/// The settings the window exposes; everything else keeps the command line's defaults.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Settings {
    preset: Preset,
    overlap: f64,
    device: Device,
    kim_weight: f32,
    threads: usize,
    coreml_units: CoreMlUnits,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Separated {
    output: PathBuf,
    vocals: PathBuf,
    instrumental: PathBuf,
    /// From `metadata.json`: the whole run, the preset that ran, and the provider.
    seconds: f64,
    preset: String,
    provider: String,
    /// Share of graph time spent outside the CPU provider, when the trace says.
    gpu_share: Option<f64>,
    /// Peak level per slice of each stem, for drawing its waveform.
    vocals_peaks: Vec<f32>,
    instrumental_peaks: Vec<f32>,
}

/// What the choose step shows about a song before it is separated.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Track {
    seconds: f64,
    rate: u32,
    channels: usize,
}

#[tauri::command]
async fn probe(input: PathBuf, lang: Lang) -> Result<Track, String> {
    on_thread(lang, move || {
        let audio = utanuki_core::audio::read(&input)?;
        Ok(Track {
            seconds: audio.channels[0].len() as f64 / audio.rate as f64,
            rate: audio.rate,
            channels: audio.channels.len(),
        })
    })
    .await
}

/// The loudest sample in each of `slices` equal slices of the file, across channels.
fn peaks(path: &Path, slices: usize) -> anyhow::Result<Vec<f32>> {
    let audio = utanuki_core::audio::read(path)?;
    let len = audio.channels[0].len();
    Ok((0..slices)
        .map(|i| {
            let range =
                i * len / slices..((i + 1) * len / slices).max(i * len / slices + 1).min(len);
            audio
                .channels
                .iter()
                .flat_map(|c| c[range.clone()].iter())
                .fold(0f32, |m, s| m.max(s.abs()))
        })
        .collect())
}

/// Share of the providers' graph time that ran outside the CPU provider, over all models.
fn gpu_share(metadata: &serde_json::Value) -> Option<f64> {
    let (mut total, mut off_cpu) = (0.0, 0.0);
    for model in metadata["models"].as_array()? {
        for (provider, us) in model["provider_duration_us"].as_object()? {
            let us = us.as_f64().unwrap_or(0.0);
            total += us;
            if provider != "CPUExecutionProvider" {
                off_cpu += us;
            }
        }
    }
    (total > 0.0).then(|| off_cpu / total)
}

/// A folder name from a song's file name: no extension, nothing a file system rejects.
fn track_name(input: &Path) -> String {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let safe: String = stem
        .chars()
        .map(|c| {
            if c.is_control() || r#"/\:*?"<>|"#.contains(c) {
                '_'
            } else {
                c
            }
        })
        .take(80)
        .collect();
    let safe = safe.trim().trim_matches('.');
    if safe.is_empty() {
        "track".into()
    } else {
        safe.into()
    }
}

/// `{dir}/{stamp}_{track}` for a run, or with `-2`, `-3`, … if that exists.
fn run_dir(dir: &Path, stamp: &str, input: &Path) -> PathBuf {
    let base = format!("{stamp}_{}", track_name(input));
    std::iter::once(dir.join(&base))
        .chain((2..).map(|n| dir.join(format!("{base}-{n}"))))
        .find(|p| !p.exists())
        .expect("some suffix is free")
}

fn read_metadata(output: &Path) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::from_slice(&std::fs::read(
        output.join("metadata.json"),
    )?)?)
}

/// A finished run, as the done step shows it.
fn load_run(output: &Path) -> anyhow::Result<Separated> {
    let metadata = read_metadata(output)?;
    Ok(Separated {
        vocals_peaks: peaks(&output.join("vocals.wav"), 480)?,
        instrumental_peaks: peaks(&output.join("instrumental.wav"), 480)?,
        vocals: output.join("vocals.wav"),
        instrumental: output.join("instrumental.wav"),
        output: output.to_path_buf(),
        seconds: metadata["separation_seconds"].as_f64().unwrap_or(0.0),
        preset: metadata["preset"].as_str().unwrap_or("").into(),
        provider: metadata["provider_selected"].as_str().unwrap_or("").into(),
        gpu_share: gpu_share(&metadata),
    })
}

/// Let the window play the stems under `dir`.
fn allow_playback(handle: &tauri::AppHandle, dir: &Path) -> Result<(), String> {
    handle
        .asset_protocol_scope()
        .allow_directory(dir, true)
        .map_err(|e| e.to_string())
}

/// Where runs go unless the settings say otherwise: `utanuki` in the user's Music folder.
#[tauri::command]
fn default_output_dir(handle: tauri::AppHandle) -> Result<PathBuf, String> {
    handle
        .path()
        .audio_dir()
        .map(|d| d.join("utanuki"))
        .map_err(|e| e.to_string())
}

/// A past run in the output folder.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PastRun {
    output: PathBuf,
    /// The song's file name, from `metadata.json`.
    name: String,
    seconds: f64,
}

/// The runs in `dir`, newest first: every folder with a readable `metadata.json` and both stems.
fn past_runs(dir: &Path) -> Vec<PastRun> {
    let mut runs: Vec<PastRun> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| {
            let output = e.path();
            if !output.join("vocals.wav").is_file() || !output.join("instrumental.wav").is_file() {
                return None;
            }
            let metadata = read_metadata(&output).ok()?;
            let name = metadata["input"]
                .as_str()
                .and_then(|p| Path::new(p).file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| e.file_name().to_string_lossy().into_owned());
            Some(PastRun {
                seconds: metadata["separation_seconds"].as_f64().unwrap_or(0.0),
                output,
                name,
            })
        })
        .collect();
    // Folder names start with the date and time, so the newest sort last.
    runs.sort_by(|a, b| b.output.cmp(&a.output));
    runs.truncate(200);
    runs
}

#[tauri::command]
fn history(dir: PathBuf, handle: tauri::AppHandle) -> Result<Vec<PastRun>, String> {
    if dir.is_dir() {
        allow_playback(&handle, &dir)?;
    }
    Ok(past_runs(&dir))
}

#[tauri::command]
async fn open_run(
    output: PathBuf,
    lang: Lang,
    handle: tauri::AppHandle,
) -> Result<Separated, String> {
    allow_playback(&handle, &output)?;
    on_thread(lang, move || load_run(&output)).await
}

#[tauri::command]
async fn separate(
    input: PathBuf,
    settings: Settings,
    output_dir: PathBuf,
    lang: Lang,
    handle: tauri::AppHandle,
    app: State<'_, App>,
    on_event: Channel<Event>,
) -> Result<Separated, String> {
    let _job = Job::claim(&app.busy)?;
    std::fs::create_dir_all(&output_dir).map_err(|e| format!("{}: {e}", output_dir.display()))?;
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
    let output = run_dir(&output_dir, &stamp, &input);
    app.runtime_loaded.store(true, Ordering::Release);
    let target = output.clone();
    let result = on_thread(lang, move || {
        let opts = utanuki_core::Options {
            preset: settings.preset,
            kim_model: kim_model()?,
            leapxe_model: leapxe_model()?,
            kim_weight: settings.kim_weight,
            runtime: None,
            device: settings.device,
            gpu_id: 0,
            strict_gpu: false,
            threads: settings.threads,
            overlap: settings.overlap,
            profile: false,
            coreml_units: settings.coreml_units,
            coreml_dir: None,
            coreml_cache: true,
        };
        utanuki_core::separate(&input, &target, &opts, &Window::new(on_event, lang))?;
        // Remember which song this was, for the history.
        let mut metadata = read_metadata(&target)?;
        metadata["input"] = input.to_string_lossy().into_owned().into();
        std::fs::write(
            target.join("metadata.json"),
            serde_json::to_vec_pretty(&metadata)?,
        )?;
        load_run(&target)
    })
    .await?;
    allow_playback(&handle, &output)?;
    Ok(result)
}

#[tauri::command]
fn restart(handle: tauri::AppHandle) {
    handle.restart();
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(App::default())
        .invoke_handler(tauri::generate_handler![
            status,
            setup,
            probe,
            default_output_dir,
            history,
            open_run,
            separate,
            restart
        ])
        .run(tauri::generate_context!())
        .expect("error while running the utanuki app");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_dir_is_stamped_named_after_the_song_and_numbered_on_collision() {
        let dir = tempfile::tempdir().unwrap();
        let input = Path::new("/music/My: Song?.flac");
        let first = run_dir(dir.path(), "20261204_153012", input);
        assert_eq!(first, dir.path().join("20261204_153012_My_ Song_"));
        std::fs::create_dir(&first).unwrap();
        assert_eq!(
            run_dir(dir.path(), "20261204_153012", input),
            dir.path().join("20261204_153012_My_ Song_-2")
        );
    }

    #[test]
    fn past_runs_lists_complete_runs_newest_first() {
        let dir = tempfile::tempdir().unwrap();
        for (name, complete) in [
            ("20261204_100000_a", true),
            ("20261205_100000_b", true),
            ("20261206_100000_c", false),
        ] {
            let run = dir.path().join(name);
            std::fs::create_dir(&run).unwrap();
            std::fs::write(run.join("vocals.wav"), b"").unwrap();
            if complete {
                std::fs::write(run.join("instrumental.wav"), b"").unwrap();
                std::fs::write(
                    run.join("metadata.json"),
                    br#"{"input":"/music/b.wav","separation_seconds":12.5}"#,
                )
                .unwrap();
            }
        }
        let runs = past_runs(dir.path());
        assert_eq!(runs.len(), 2, "the incomplete run is left out");
        assert_eq!(runs[0].output, dir.path().join("20261205_100000_b"));
        assert_eq!(runs[0].name, "b.wav");
        assert_eq!(runs[0].seconds, 12.5);
        assert!(past_runs(&dir.path().join("missing")).is_empty());
    }

    #[test]
    fn gpu_share_is_the_off_cpu_fraction_of_all_models() {
        let metadata = serde_json::json!({"models": [
            {"provider_duration_us": {"CoreMLExecutionProvider": 30.0, "CPUExecutionProvider": 10.0}},
            {"provider_duration_us": {"CoreMLExecutionProvider": 60.0}},
        ]});
        assert_eq!(gpu_share(&metadata), Some(0.9));
        assert_eq!(gpu_share(&serde_json::json!({"models": []})), None);
    }
}
