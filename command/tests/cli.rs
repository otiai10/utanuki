use std::process::Command;
/// The command in an English locale, whatever the caller's is.
fn binary() -> Command {
    in_locale("en_US.UTF-8")
}
fn in_locale(lang: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_utanuki"));
    command
        .env_remove("LC_ALL")
        .env_remove("LC_MESSAGES")
        .env("LANG", lang);
    command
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
#[test]
fn only_setup_is_a_subcommand() {
    let r = binary().arg("--help").output().unwrap();
    let help = String::from_utf8_lossy(&r.stdout);
    let commands = help.split("Commands:").nth(1).unwrap();
    let commands = commands.split("Arguments:").next().unwrap();
    assert!(commands.contains("setup"), "{help}");
    for gone in ["download-runtime", "download-model", "devices", "help"] {
        assert!(
            !commands.lines().any(|l| l.trim_start().starts_with(gone)),
            "{gone} is still listed:\n{help}"
        );
    }
}
#[test]
fn removed_subcommands_are_treated_as_files() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["download-runtime", "devices", "help"] {
        let r = binary().arg(name).current_dir(dir.path()).output().unwrap();
        assert!(!r.status.success());
        assert!(
            !String::from_utf8_lossy(&r.stderr).contains("Usage:"),
            "{name} was parsed as a subcommand"
        );
    }
}
#[test]
fn setup_check_on_an_empty_home_downloads_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let r = binary()
        .args(["setup", "--check"])
        .env("UTANUKI_HOME", dir.path())
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(r.status.success());
    let out = String::from_utf8_lossy(&r.stdout);
    assert!(out.contains("Runtime: not found"), "{out}");
    assert!(out.contains("kim-vocal-2.onnx"), "{out}");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}
#[test]
fn setup_check_follows_a_japanese_locale() {
    let dir = tempfile::tempdir().unwrap();
    let r = in_locale("ja_JP.UTF-8")
        .args(["setup", "--check"])
        .env("UTANUKI_HOME", dir.path())
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(dir.path())
        .output()
        .unwrap();
    assert!(r.status.success());
    let out = String::from_utf8_lossy(&r.stdout);
    assert!(out.contains("ランタイム: なし"), "{out}");
    assert!(out.contains("データの場所:"), "{out}");
}
#[test]
fn errors_follow_a_japanese_locale() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.wav");
    let r = in_locale("ja_JP.UTF-8").arg(&missing).output().unwrap();
    assert!(!r.status.success());
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("を開けません"), "{err}");

    let r = in_locale("ja_JP.UTF-8")
        .args(["song.wav", "--threads", "0"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("--threads は 1 以上"), "{err}");

    let model = dir.path().join("bad.onnx");
    std::fs::write(&model, b"not weights").unwrap();
    let song = dir.path().join("song.wav");
    utanuki_core::audio::write(&song, &[vec![0.0; 4410], vec![0.0; 4410]], 44100).unwrap();
    let r = in_locale("ja_JP.UTF-8")
        .arg(&song)
        .args(["--preset", "kim", "--model"])
        .arg(&model)
        .env("ORT_DYLIB_PATH", dir.path().join("no-runtime"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("SHA-256 が"), "{err}");
    assert!(err.contains("utanuki setup"), "{err}");

    // A message that explains an OS error, deeper in the chain.
    let r = in_locale("ja_JP.UTF-8")
        .arg(&song)
        .args(["--preset", "kim", "--model"])
        .arg(dir.path().join("missing.onnx"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("のモデル"), "{err}");
    assert!(err.contains("を開けません"), "{err}");
}
#[test]
fn lc_all_wins_over_lang() {
    let r = in_locale("ja_JP.UTF-8")
        .env("LC_ALL", "C")
        .args(["song.wav", "--threads", "0"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("--threads must be positive"), "{err}");
}
