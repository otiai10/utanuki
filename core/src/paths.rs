//! Where utanuki keeps what `utanuki setup` downloads: one directory per user, not per working
//! directory, so `utanuki song.wav` works from anywhere once the machine is set up.

use crate::{Lang, messages::Msg};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// The data directory: `UTANUKI_HOME` when set, otherwise `.utanuki` in the home directory
/// (`HOME`, or `USERPROFILE` on Windows) on every platform, so instructions need no per-OS paths.
pub fn data_dir(lang: Lang) -> Result<PathBuf> {
    let var = |name| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = var("UTANUKI_HOME") {
        return Ok(dir);
    }
    let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    Ok(var(home)
        .with_context(|| Msg::HomeNotSet(home).text(lang))?
        .join(".utanuki"))
}

/// Where `utanuki setup` puts the ONNX Runtime libraries.
pub fn runtime_dir(lang: Lang) -> Result<PathBuf> {
    Ok(data_dir(lang)?.join("runtime"))
}

/// Where the models live: `models/` in the data directory.
pub fn models_dir(lang: Lang) -> Result<PathBuf> {
    Ok(data_dir(lang)?.join("models"))
}

/// A model's default path. `models/<name>` in the working directory wins when it exists, so
/// setups made before `utanuki setup` (and their Core ML caches) keep working; otherwise the
/// data directory.
pub fn model(name: &str) -> PathBuf {
    let local = Path::new("models").join(name);
    if local.exists() {
        return local;
    }
    // The error is dropped here, so its language does not matter.
    models_dir(Lang::En).map(|d| d.join(name)).unwrap_or(local)
}
