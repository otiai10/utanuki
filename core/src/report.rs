use crate::Message;
use std::time::Duration;

/// Receives what the engine is doing during a long run. Every method has a no-op default, so a
/// front end implements only what it shows. Calls arrive on the thread that runs the engine.
pub trait Reporter {
    /// A status line. The front end shows it with [`Message::text`] in its language.
    fn log(&self, _msg: &Message) {}
    /// A step that reports no progress has started (model loading, Core ML compilation).
    fn busy(&self, _msg: &Message) {}
    /// The step announced by [`Reporter::busy`] has ended.
    fn idle(&self) {}
    /// Separation with one model starts: `chunks` chunks of `steps_per_chunk` graph runs each.
    fn start(&self, _label: &str, _chunks: usize, _steps_per_chunk: usize) {}
    /// One graph run finished.
    fn step(&self) {}
    /// One chunk finished.
    fn chunk_done(&self) {}
    /// Separation with the current model finished.
    fn finish(&self) {}
    /// A download of `label` has received `done` bytes of `total` (unknown when the server does
    /// not say). Verification and unpacking after the last byte are announced with
    /// [`Reporter::busy`].
    fn download(&self, _label: &str, _done: u64, _total: Option<u64>) {}
}

/// A reporter that ignores everything.
impl Reporter for () {}

/// Human-readable duration: `42s`, `3m05s`, `1h02m03s`.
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
