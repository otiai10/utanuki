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
    Preset, Reporter,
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
    steps: Cell<usize>,
    sent: Cell<Option<Instant>>,
}

impl Window {
    fn new(channel: Channel<Event>) -> Self {
        Self {
            channel,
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
    fn log(&self, msg: &str) {
        self.send(Event::Log {
            message: msg.into(),
        });
    }
    fn busy(&self, msg: &str) {
        self.send(Event::Busy {
            message: msg.into(),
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
/// runtime) and wait for it without blocking the window.
async fn on_thread<T: Send + 'static>(
    work: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> Result<T, String> {
    let thread = std::thread::spawn(work);
    tauri::async_runtime::spawn_blocking(move || thread.join())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|_| "The engine stopped unexpectedly".to_string())?
        .map_err(|e| format!("{e:#}"))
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
    kim: bool,
    leapxe: bool,
    /// What `auto` installs on this platform.
    auto_backend: &'static str,
}

#[tauri::command]
fn status() -> Result<Status, String> {
    let status = || -> anyhow::Result<Status> {
        Ok(Status {
            data_dir: paths::data_dir()?,
            runtime: runtime::installed(&paths::runtime_dir()?).map(|(_, backend)| backend),
            kim: kim_model()?.is_file(),
            leapxe: leapxe_model()?.is_dir(),
            auto_backend: runtime::auto_backend(),
        })
    };
    status().map_err(|e| format!("{e:#}"))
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
    app: State<'_, App>,
    on_event: Channel<Event>,
) -> Result<SetupDone, String> {
    let _job = Job::claim(&app.busy)?;
    let backend = match backend.as_str() {
        "auto" => runtime::auto_backend().to_string(),
        _ => backend,
    };
    let downloaded = on_thread(move || {
        let window = Window::new(on_event);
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
}

/// `<stem>_stems` next to the input, or `<stem>_stems-2`, `-3`, … when that exists.
fn fresh_output(input: &Path) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let base = input.with_file_name(format!("{stem}_stems"));
    if !base.exists() {
        return base;
    }
    (2..)
        .map(|n| input.with_file_name(format!("{stem}_stems-{n}")))
        .find(|p| !p.exists())
        .expect("some suffix is free")
}

#[tauri::command]
async fn separate(
    input: PathBuf,
    settings: Settings,
    handle: tauri::AppHandle,
    app: State<'_, App>,
    on_event: Channel<Event>,
) -> Result<Separated, String> {
    let _job = Job::claim(&app.busy)?;
    let output = fresh_output(&input);
    let target = output.clone();
    app.runtime_loaded.store(true, Ordering::Release);
    on_thread(move || {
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
        utanuki_core::separate(&input, &target, &opts, &Window::new(on_event))
    })
    .await?;
    // Let the window play the stems.
    handle
        .asset_protocol_scope()
        .allow_directory(&output, false)
        .map_err(|e| e.to_string())?;
    Ok(Separated {
        vocals: output.join("vocals.wav"),
        instrumental: output.join("instrumental.wav"),
        output,
    })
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
        .invoke_handler(tauri::generate_handler![status, setup, separate, restart])
        .run(tauri::generate_context!())
        .expect("error while running the utanuki app");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_output_numbers_the_stems_directory_when_it_exists() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("song.wav");
        assert_eq!(fresh_output(&input), dir.path().join("song_stems"));
        std::fs::create_dir(dir.path().join("song_stems")).unwrap();
        assert_eq!(fresh_output(&input), dir.path().join("song_stems-2"));
        std::fs::create_dir(dir.path().join("song_stems-2")).unwrap();
        assert_eq!(fresh_output(&input), dir.path().join("song_stems-3"));
    }
}
