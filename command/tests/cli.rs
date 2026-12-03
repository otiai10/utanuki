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
    let p = dir.path().join("bad.onnx");
    std::fs::write(&p, b"not weights").unwrap();
    let r = binary()
        .args(["download-model", "--output"])
        .arg(&p)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("SHA-256 mismatch"));
}
