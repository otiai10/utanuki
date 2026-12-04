//! utanuki's separation engine. Front ends (the `utanuki` command, a desktop app) parse their own
//! options, call [`separate`], and render [`Reporter`] events however suits them.

pub mod audio;
pub mod dsp;
mod messages;
pub mod model;
mod onnx_rewrite;
pub mod paths;
mod pipeline;
mod report;
pub mod runtime;

pub use messages::{Lang, Message, describe};
pub use pipeline::{Options, Preset, separate};
pub use report::{Reporter, duration};
