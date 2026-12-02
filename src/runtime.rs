use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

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
        "directml" => "onnxruntime-directml",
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
    let expected = wheel["digests"]["sha256"]
        .as_str()
        .context("Missing SHA-256")?;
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
            if file.starts_with("libonnxruntime.so")
                || file.starts_with("libonnxruntime.") && file.ends_with(".dylib")
                || file == "onnxruntime.dll"
            {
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
            &serde_json::json!({"package":package,"version":"1.32.0","wheel":wheel["filename"],"sha256":expected}),
        )?,
    )?;
    std::fs::create_dir(output)?;
    for entry in std::fs::read_dir(stage.path())? {
        let e = entry?;
        std::fs::rename(e.path(), output.join(e.file_name()))?;
    }
    Ok(output.join(main).canonicalize()?)
}
