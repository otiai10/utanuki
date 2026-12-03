use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

/// SHA-256 of every vendor wheel this build accepts (ONNX Runtime 1.32.0, cp312).
/// Pinned in the binary so a tampered index entry cannot substitute a different wheel.
/// `onnxruntime-directml` 1.32.0 is not published on PyPI, so DirectML needs `--runtime`.
const PINNED_WHEELS: &[(&str, &str)] = &[
    (
        "onnxruntime-1.32.0-cp312-cp312-macosx_14_0_arm64.whl",
        "d52510bbbcc880c13b826f7d75cdf33ac5cf0bb864d960000fc29ce73f0cb83e",
    ),
    (
        "onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl",
        "e36c187006e7a7c8b8d6d57f1a209dd63f52430dca6c282b177718ad6b841054",
    ),
    (
        "onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        "99e1074c4b2197accd5073052a465361be17b89c093b8ffb6e6bd8f986c52df8",
    ),
    (
        "onnxruntime-1.32.0-cp312-cp312-win_amd64.whl",
        "efe7456952c243a05a53d5b8732953625144642c2f3989094277f6217f0c0c40",
    ),
    (
        "onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        "09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36",
    ),
    (
        "onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_34_aarch64.whl",
        "44c135429a1a24a5b7fa417dc0164164c34aadc1c6c03273a5b918a1339530f2",
    ),
    (
        "onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl",
        "d8bc5d7668872889d605c1e7253581e021db7dea41a142ad2ab78d6d96f3f289",
    ),
];

/// Whether `file` is the ONNX Runtime library itself (not a provider plugin).
fn is_library(file: &str) -> bool {
    file.starts_with("libonnxruntime.so")
        || file.starts_with("libonnxruntime.") && file.ends_with(".dylib")
        || file == "onnxruntime.dll"
}

/// The backend `auto` stands for on this platform. Only macOS has a GPU runtime that is both
/// downloadable and verified on hardware (Core ML); elsewhere it is the CPU runtime, and a GPU
/// runtime must be asked for by name.
pub fn auto_backend() -> &'static str {
    if cfg!(target_os = "macos") {
        "coreml"
    } else {
        "cpu"
    }
}

/// The runtime library installed in `dir` by [`download`], and the backend it was set up for.
pub fn installed(dir: &Path) -> Option<(PathBuf, String)> {
    let provenance: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("provenance.json")).ok()?).ok()?;
    let backend = provenance["backend"].as_str().unwrap_or("").to_string();
    let library = match provenance["library"].as_str() {
        Some(name) => dir.join(name),
        // Runtimes downloaded before the provenance recorded the library's name.
        None => std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok())
            .find(|e| e.file_name().to_str().is_some_and(is_library))?
            .path(),
    };
    library.is_file().then_some((library, backend))
}

/// Make `dir` hold the runtime for `backend`: keep it when it already does, otherwise download it
/// and only then replace what was there. Returns the library and whether it was downloaded.
pub fn ensure(backend: &str, dir: &Path) -> Result<(PathBuf, bool)> {
    if let Some((library, have)) = installed(dir) {
        if have == backend {
            return Ok((library, false));
        }
    }
    let fresh = dir.with_extension("new");
    if fresh.exists() {
        std::fs::remove_dir_all(&fresh)?;
    }
    download(backend, &fresh)?;
    if dir.exists() {
        std::fs::remove_dir_all(dir)?;
    }
    std::fs::rename(&fresh, dir)?;
    let (library, _) = installed(dir).context("Runtime missing after download")?;
    Ok((library, true))
}

/// Extract only the vendor's native libraries from a wheel; never install or run Python.
pub fn download(backend: &str, output: &Path) -> Result<PathBuf> {
    ensure!(
        !output.exists(),
        "Runtime destination exists: {}",
        output.display()
    );
    let package = match backend {
        "cpu" | "coreml" => "onnxruntime",
        "cuda" => "onnxruntime-gpu",
        "directml" => bail!(
            "onnxruntime-directml 1.32.0 is not published on PyPI (its last release is 1.24.4). \
             Install a DirectML build of ONNX Runtime manually and pass --runtime"
        ),
        _ => bail!("Choose cpu, coreml, cuda or directml"),
    };
    let platform = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "manylinux",
        ("linux", "aarch64") => "manylinux",
        ("macos", _) => "macosx",
        ("windows", "x86_64") => "win_amd64",
        _ => bail!("Install a compatible ONNX Runtime manually for this platform"),
    };
    let arch = match std::env::consts::ARCH {
        "x86_64" if platform == "macosx" => "universal2",
        "x86_64" => "x86_64",
        "aarch64" if platform == "macosx" => "arm64",
        "aarch64" => "aarch64",
        _ => "",
    };
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(1800))
        .build()?;
    let metadata: serde_json::Value = serde_json::from_str(
        &client
            .get(format!("https://pypi.org/pypi/{package}/1.32.0/json"))
            .send()?
            .error_for_status()?
            .text()?,
    )?;
    let wheel=metadata["urls"].as_array().context("Missing wheel metadata")?.iter().find(|v|{
        let name=v["filename"].as_str().unwrap_or("");
        name.ends_with(".whl") && name.contains("cp312") && name.contains(platform) &&
            (platform=="win_amd64" || name.contains(arch) || (platform=="macosx" && name.contains("universal2")))
    }).context("No matching vendor runtime wheel at pinned version; use --runtime with a manually installed library")?;
    let url = wheel["url"].as_str().context("Missing wheel URL")?;
    ensure!(
        url.starts_with("https://files.pythonhosted.org/"),
        "Unexpected wheel download origin"
    );
    let filename = wheel["filename"]
        .as_str()
        .context("Missing wheel filename")?;
    let expected = PINNED_WHEELS
        .iter()
        .find(|(name, _)| *name == filename)
        .map(|(_, sha)| *sha)
        .with_context(|| {
            format!("Wheel {filename} is not in the pinned list; use --runtime with a manually installed library")
        })?;
    ensure!(
        wheel["digests"]["sha256"].as_str() == Some(expected),
        "Index digest for {filename} differs from the pinned digest"
    );
    let mut response = client.get(url).send()?.error_for_status()?;
    let mut tmp = tempfile::tempfile()?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        tmp.write_all(&buf[..n])?;
    }
    ensure!(
        format!("{:x}", hash.finalize()) == expected,
        "Runtime wheel checksum mismatch"
    );
    let mut zip = zip::ZipArchive::new(tmp)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let stage = tempfile::tempdir_in(parent)?;
    let mut main = None;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        let file = Path::new(&name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if name.contains("/capi/")
            && (file.starts_with("libonnxruntime")
                || file == "onnxruntime.dll"
                || file.starts_with("onnxruntime_providers_"))
        {
            let mut dest = File::create(stage.path().join(file))?;
            std::io::copy(&mut entry, &mut dest)?;
            if is_library(file) {
                main = Some(file.to_string());
            }
        }
        if name.ends_with("/LICENSE") || name.ends_with("/ThirdPartyNotices.txt") {
            let mut dest = File::create(stage.path().join(file))?;
            std::io::copy(&mut entry, &mut dest)?;
        }
    }
    let main =
        main.context("Vendor package contains no standalone runtime library for this platform")?;
    std::fs::write(
        stage.path().join("provenance.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"package":package,"backend":backend,"library":main,"version":"1.32.0","wheel":wheel["filename"],"sha256":expected}),
        )?,
    )?;
    std::fs::create_dir(output)?;
    for entry in std::fs::read_dir(stage.path())? {
        let e = entry?;
        std::fs::rename(e.path(), output.join(e.file_name()))?;
    }
    Ok(output.join(main).canonicalize()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_reads_the_library_named_in_the_provenance() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("libonnxruntime.1.32.0.dylib"), b"").unwrap();
        std::fs::write(
            dir.path().join("provenance.json"),
            br#"{"backend":"coreml","library":"libonnxruntime.1.32.0.dylib"}"#,
        )
        .unwrap();
        let (library, backend) = installed(dir.path()).unwrap();
        assert_eq!(library, dir.path().join("libonnxruntime.1.32.0.dylib"));
        assert_eq!(backend, "coreml");
    }

    #[test]
    fn installed_finds_the_library_in_an_older_runtime() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("libonnxruntime_providers_shared.so"), b"").unwrap();
        std::fs::write(dir.path().join("libonnxruntime.so.1.32.0"), b"").unwrap();
        std::fs::write(
            dir.path().join("provenance.json"),
            br#"{"package":"onnxruntime"}"#,
        )
        .unwrap();
        let (library, backend) = installed(dir.path()).unwrap();
        assert_eq!(library, dir.path().join("libonnxruntime.so.1.32.0"));
        assert_eq!(backend, "");
    }

    #[test]
    fn installed_is_none_without_a_runtime() {
        let dir = tempfile::tempdir().unwrap();
        assert!(installed(dir.path()).is_none());
        std::fs::write(
            dir.path().join("provenance.json"),
            br#"{"backend":"cpu","library":"missing.so"}"#,
        )
        .unwrap();
        assert!(installed(dir.path()).is_none());
    }
}
