//! Where utanuki keeps what `utanuki setup` downloads: one directory per user, not per working
//! directory, so `utanuki song.wav` works from anywhere once the machine is set up.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// The data directory: `UTANUKI_HOME` when set, otherwise
/// `~/Library/Application Support/utanuki` (macOS), `%APPDATA%\utanuki` (Windows),
/// or `$XDG_DATA_HOME/utanuki` / `~/.local/share/utanuki` (elsewhere).
pub fn data_dir() -> Result<PathBuf> {
    let var = |name| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = var("UTANUKI_HOME") {
        return Ok(dir);
    }
    let base = if cfg!(target_os = "windows") {
        var("APPDATA").context("APPDATA is not set; set UTANUKI_HOME")?
    } else {
        let home = || var("HOME").context("HOME is not set; set UTANUKI_HOME");
        if cfg!(target_os = "macos") {
            home()?.join("Library/Application Support")
        } else {
            match var("XDG_DATA_HOME").filter(|p| p.is_absolute()) {
                Some(dir) => dir,
                None => home()?.join(".local/share"),
            }
        }
    };
    Ok(base.join("utanuki"))
}

/// Where `utanuki setup` puts the ONNX Runtime libraries.
pub fn runtime_dir() -> Result<PathBuf> {
    Ok(data_dir()?.join("runtime"))
}

/// Where the models live: `models/` in the data directory.
pub fn models_dir() -> Result<PathBuf> {
    Ok(data_dir()?.join("models"))
}

/// A model's default path. `models/<name>` in the working directory wins when it exists, so
/// setups made before `utanuki setup` (and their Core ML caches) keep working; otherwise the
/// data directory.
pub fn model(name: &str) -> PathBuf {
    let local = Path::new("models").join(name);
    if local.exists() {
        return local;
    }
    models_dir().map(|d| d.join(name)).unwrap_or(local)
}
