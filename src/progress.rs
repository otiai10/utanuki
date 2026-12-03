//! Progress for long runs: a live bar with ETA on a terminal, one line per chunk otherwise.

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::{
    io::IsTerminal,
    sync::OnceLock,
    time::{Duration, Instant},
};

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

pub fn duration(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 {
        format!("{}h{:02}m{:02}s", s / 3600, s / 60 % 60, s % 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// A spinner with elapsed time for steps that report no progress (model loading, Core ML compilation).
pub fn spinner(msg: String) -> ProgressBar {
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
pub struct Task {
    pub bar: ProgressBar,
    label: String,
    chunks: usize,
    steps: usize,
    done: usize,
    started: Instant,
}

impl Task {
    pub fn new(label: String, chunks: usize, steps: usize) -> Self {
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

    pub fn chunk_done(&mut self) {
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

    pub fn finish(self) {
        self.bar.finish_and_clear();
        log(format!(
            "{}: separated {} chunks in {}",
            self.label,
            self.chunks,
            duration(self.started.elapsed())
        ));
    }
}
