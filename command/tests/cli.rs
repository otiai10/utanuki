use std::process::Command;
fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_utanuki"))
}
#[test]
fn help_and_version_without_runtime() {
    assert!(binary().arg("--help").status().unwrap().success());
    assert!(binary().arg("--version").status().unwrap().success());
}
#[test]
fn refuses_existing_directory() {
    let dir = tempfile::tempdir().unwrap();
    let r = binary()
        .args(["missing.wav", "-o"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("Output exists"));
}
#[test]
fn invalid_overlap_fails_before_runtime() {
    for value in ["NaN", "1.0", "-0.1"] {
        let r = binary()
            .args(["missing.wav", "--overlap", value])
            .output()
            .unwrap();
        assert!(!r.status.success());
    }
}
#[test]
fn corrupt_model_is_rejected_without_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("bad.onnx");
    std::fs::write(&model, b"not weights").unwrap();
    let song = dir.path().join("song.wav");
    utanuki_core::audio::write(&song, &[vec![0.0; 4410], vec![0.0; 4410]], 44100).unwrap();
    let r = binary()
        .arg(&song)
        .args(["--preset", "kim", "--model"])
        .arg(&model)
        .env("ORT_DYLIB_PATH", dir.path().join("no-runtime"))
        .output()
        .unwrap();
    assert!(!r.status.success());
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("SHA-256 mismatch"), "{err}");
    assert!(err.contains("utanuki setup"), "{err}");
}
