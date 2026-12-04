//! Progress for long runs: a live bar with ETA on a terminal, one line per chunk otherwise.

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::{
    cell::RefCell,
    io::IsTerminal,
    sync::OnceLock,
    time::{Duration, Instant},
};
use utanuki_core::{Lang, Message, Reporter, duration};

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
    lang: Lang,
    bar: ProgressBar,
    label: String,
    chunks: usize,
    steps: usize,
    done: usize,
    started: Instant,
}

impl Task {
    fn new(lang: Lang, label: String, chunks: usize, steps: usize) -> Self {
        let bar = multi().add(ProgressBar::new((chunks * steps) as u64));
        bar.set_style(
            ProgressStyle::with_template(lang.pick(
                "{prefix} [{bar:32}] {percent:>3}%  チャンク {msg}  経過 {elapsed}、残り約 {eta}",
                "{prefix} [{bar:32}] {percent:>3}%  chunk {msg}  {elapsed} elapsed, ~{eta} left",
            ))
            .expect("template")
            .progress_chars("=> "),
        );
        bar.set_prefix(label.clone());
        bar.set_message(format!("0/{chunks}"));
        Self {
            lang,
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
            let (label, done, chunks) = (&self.label, self.done, self.chunks);
            let percent = 100 * done / chunks;
            let (elapsed, left) = (duration(elapsed), duration(left));
            log(self.lang.pick(
                format!(
                    "{label}: チャンク {done}/{chunks}（{percent}%）、経過 {elapsed}、残り約 {left}"
                ),
                format!(
                    "{label}: chunk {done}/{chunks} ({percent}%), {elapsed} elapsed, ~{left} left"
                ),
            ));
        }
    }

    fn finish(self) {
        self.bar.finish_and_clear();
        let (label, chunks, took) = (&self.label, self.chunks, duration(self.started.elapsed()));
        log(self.lang.pick(
            format!("{label}: {chunks} チャンクを {took} で分離しました"),
            format!("{label}: separated {chunks} chunks in {took}"),
        ));
    }
}

/// Renders engine events on stderr: a spinner while loading, a bar with ETA while separating.
#[derive(Default)]
pub struct Terminal {
    lang: Lang,
    spinner: RefCell<Option<ProgressBar>>,
    task: RefCell<Option<Task>>,
    /// The byte bar of the download in progress, and its label.
    download: RefCell<Option<(String, ProgressBar)>>,
}

impl Terminal {
    pub fn new(lang: Lang) -> Self {
        Self {
            lang,
            ..Self::default()
        }
    }
}

const MIB: u64 = 1024 * 1024;

impl Reporter for Terminal {
    fn log(&self, msg: &Message) {
        log(msg.text(self.lang));
    }
    fn busy(&self, msg: &Message) {
        if let Some((_, bar)) = self.download.borrow_mut().take() {
            bar.finish_and_clear();
        }
        *self.spinner.borrow_mut() = Some(spinner(msg.text(self.lang)));
    }
    fn idle(&self) {
        if let Some(s) = self.spinner.borrow_mut().take() {
            s.finish_and_clear();
        }
    }
    fn start(&self, label: &str, chunks: usize, steps_per_chunk: usize) {
        *self.task.borrow_mut() = Some(Task::new(
            self.lang,
            label.to_string(),
            chunks,
            steps_per_chunk,
        ));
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
                ProgressStyle::with_template(self.lang.pick(
                    "{prefix} [{bar:32}] {bytes}/{total_bytes}  {bytes_per_sec}、残り約 {eta}",
                    "{prefix} [{bar:32}] {bytes}/{total_bytes}  {bytes_per_sec}, ~{eta} left",
                ))
                .expect("template")
                .progress_chars("=> "),
            );
            bar.set_prefix(label.to_string());
            *slot = Some((label.to_string(), bar));
        }
        let (_, bar) = slot.as_ref().expect("set above");
        if !interactive() && done / (64 * MIB) != bar.position() / (64 * MIB) {
            let mib = done / MIB;
            log(self.lang.pick(
                format!("{label}: {mib} MiB ダウンロードしました"),
                format!("{label}: downloaded {mib} MiB"),
            ));
        }
        bar.set_position(done);
    }
}
