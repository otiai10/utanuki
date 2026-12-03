//! Progress for long runs: a live bar with ETA on a terminal, one line per chunk otherwise.

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::{
    cell::RefCell,
    io::IsTerminal,
    sync::OnceLock,
    time::{Duration, Instant},
};
use utanuki_core::{Reporter, duration};

fn multi() -> &'static MultiProgress {
    static M: OnceLock<MultiProgress> = OnceLock::new();
    M.get_or_init(|| MultiProgress::with_draw_target(ProgressDrawTarget::stderr()))
}

fn interactive() -> bool {
    std::io::stderr().is_terminal()
}

/// Print a status line without breaking an active bar.
pub fn log(msg: impl AsRef<str>) {
    if interactive() {
        let _ = multi().println(msg.as_ref());
    } else {
        eprintln!("{}", msg.as_ref());
    }
}

/// A spinner with elapsed time for steps that report no progress (model loading, Core ML compilation).
fn spinner(msg: String) -> ProgressBar {
    let pb = multi().add(ProgressBar::new_spinner());
    pb.set_style(ProgressStyle::with_template("{spinner} {msg} ({elapsed})").expect("template"));
    pb.enable_steady_tick(Duration::from_millis(200));
    if !interactive() {
        log(&msg);
    }
    pb.set_message(msg);
    pb
}

/// Separation progress for one model, counted in graph runs (`steps` per chunk).
struct Task {
    bar: ProgressBar,
    label: String,
    chunks: usize,
    steps: usize,
    done: usize,
    started: Instant,
}

impl Task {
    fn new(label: String, chunks: usize, steps: usize) -> Self {
        let bar = multi().add(ProgressBar::new((chunks * steps) as u64));
        bar.set_style(
            ProgressStyle::with_template(
                "{prefix} [{bar:32}] {percent:>3}%  chunk {msg}  {elapsed} elapsed, ~{eta} left",
            )
            .expect("template")
            .progress_chars("=> "),
        );
        bar.set_prefix(label.clone());
        bar.set_message(format!("0/{chunks}"));
        Self {
            bar,
            label,
            chunks,
            steps,
            done: 0,
            started: Instant::now(),
        }
    }

    fn chunk_done(&mut self) {
        self.done += 1;
        self.bar.set_position((self.done * self.steps) as u64);
        self.bar
            .set_message(format!("{}/{}", self.done, self.chunks));
        if !interactive() {
            let elapsed = self.started.elapsed();
            let left = elapsed.mul_f64((self.chunks - self.done) as f64 / self.done as f64);
            log(format!(
                "{}: chunk {}/{} ({}%), {} elapsed, ~{} left",
                self.label,
                self.done,
                self.chunks,
                100 * self.done / self.chunks,
                duration(elapsed),
                duration(left)
            ));
        }
    }

    fn finish(self) {
        self.bar.finish_and_clear();
        log(format!(
            "{}: separated {} chunks in {}",
            self.label,
            self.chunks,
            duration(self.started.elapsed())
        ));
    }
}

/// Renders engine events on stderr: a spinner while loading, a bar with ETA while separating.
#[derive(Default)]
pub struct Terminal {
    spinner: RefCell<Option<ProgressBar>>,
    task: RefCell<Option<Task>>,
    /// The byte bar of the download in progress, and its label.
    download: RefCell<Option<(String, ProgressBar)>>,
}

const MIB: u64 = 1024 * 1024;

impl Reporter for Terminal {
    fn log(&self, msg: &str) {
        log(msg);
    }
    fn busy(&self, msg: &str) {
        if let Some((_, bar)) = self.download.borrow_mut().take() {
            bar.finish_and_clear();
        }
        *self.spinner.borrow_mut() = Some(spinner(msg.to_string()));
    }
    fn idle(&self) {
        if let Some(s) = self.spinner.borrow_mut().take() {
            s.finish_and_clear();
        }
    }
    fn start(&self, label: &str, chunks: usize, steps_per_chunk: usize) {
        *self.task.borrow_mut() = Some(Task::new(label.to_string(), chunks, steps_per_chunk));
    }
    fn step(&self) {
        if let Some(t) = self.task.borrow().as_ref() {
            t.bar.inc(1);
        }
    }
    fn chunk_done(&self) {
        if let Some(t) = self.task.borrow_mut().as_mut() {
            t.chunk_done();
        }
    }
    fn finish(&self) {
        if let Some(t) = self.task.borrow_mut().take() {
            t.finish();
        }
    }
    fn download(&self, label: &str, done: u64, total: Option<u64>) {
        let mut slot = self.download.borrow_mut();
        if slot.as_ref().is_none_or(|(l, _)| l != label) {
            let bar = multi().add(match total {
                Some(t) => ProgressBar::new(t),
                None => ProgressBar::no_length(),
            });
            bar.set_style(
                ProgressStyle::with_template(
                    "{prefix} [{bar:32}] {bytes}/{total_bytes}  {bytes_per_sec}, ~{eta} left",
                )
                .expect("template")
                .progress_chars("=> "),
            );
            bar.set_prefix(label.to_string());
            *slot = Some((label.to_string(), bar));
        }
        let (_, bar) = slot.as_ref().expect("set above");
        if !interactive() && done / (64 * MIB) != bar.position() / (64 * MIB) {
            log(format!("{label}: downloaded {} MiB", done / MIB));
        }
        bar.set_position(done);
    }
}
