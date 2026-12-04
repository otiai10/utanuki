//! The help in Japanese. The arguments stay defined once (on `Cli`), with their groups; this
//! replaces only what help shows: headings, descriptions and value names. Defaults and choices are
//! read from the arguments, so they cannot drift from what the parser accepts.

use clap::{Arg, ArgAction, Command};

const TEMPLATE: &str = "\
{about-with-newline}
使い方: {usage}

{all-args}{after-help}";

const USAGE: &str =
    "utanuki [オプション] <曲のファイル>\n        utanuki setup [--backend <種類>] [--check]";

const ENVIRONMENT: &str = "\
環境変数:
  UTANUKI_HOME    utanuki setup がランタイムとモデルを置く場所（既定: ~/.utanuki）
  ORT_DYLIB_PATH  --runtime を省いたときに使う ONNX Runtime ライブラリ";

/// The Japanese of each group heading on `Cli`.
const HEADINGS: [(&str, &str); 4] = [
    (crate::SEPARATION, "分離"),
    (crate::HARDWARE, "ハードウェア"),
    (
        crate::FILES,
        "ファイル（utanuki setup の後は自動で見つかる）",
    ),
    (crate::DIAGNOSTICS, "キャッシュと調査"),
];

/// What help says about one argument in Japanese.
struct Text {
    id: &'static str,
    value_name: Option<&'static str>,
    help: &'static str,
    /// A description for each choice, by its name.
    choices: &'static [(&'static str, &'static str)],
}

const fn text(id: &'static str, value_name: Option<&'static str>, help: &'static str) -> Text {
    Text {
        id,
        value_name,
        help,
        choices: &[],
    }
}

/// Every argument of `utanuki` (but help and version), in Japanese. A test checks that none is
/// missing.
const ROOT: &[Text] = &[
    text(
        "input",
        Some("曲のファイル"),
        "分ける音声ファイル（WAV・FLAC・MP3・AAC/M4A・OGG。読めるかは Symphonia の対応による）",
    ),
    text(
        "output",
        Some("フォルダ"),
        "出力先。省くと、曲の隣の「曲名_stems」",
    ),
    Text {
        choices: &[
            ("auto", "Leap Xe があればアンサンブル、なければ Kim だけ"),
            ("kim", "Kim Vocal 2 だけ"),
            ("leapxe", "Leap Xe だけ"),
            ("ensemble", "両方を混ぜる"),
        ],
        ..text("preset", Some("方式"), "ボーカルを分けるモデル")
    },
    text(
        "kim_weight",
        Some("重み"),
        "アンサンブルでの Kim の重み。残りが Leap Xe（ボーカル = w×Kim + (1−w)×LeapXe）。重なり 0.75 で MUSDB の 16 曲を測り、0.15 が最良だった（PyTorch では 0.3）",
    ),
    text(
        "overlap",
        Some("割合"),
        "隣のチャンクと重ねる割合。0.75 は 0.5 より MUSDB の 16 曲すべてで良かった（ボーカルで Kim +0.05 dB、Leap Xe +0.14 dB）が、モデルの呼び出しは 2 倍になる",
    ),
    Text {
        choices: &[
            (
                "auto",
                "ランタイムが使えるものを CUDA、Core ML（macOS）、DirectML（Windows）の順に選び、なければ CPU",
            ),
            ("cpu", "CPU"),
            ("cuda", "NVIDIA の GPU（CUDA）"),
            ("coreml", "Apple の Core ML（macOS）"),
            ("directml", "DirectML（Windows）"),
        ],
        ..text("device", Some("種類"), "モデルを動かす場所")
    },
    text(
        "gpu_id",
        Some("番号"),
        "GPU が複数あるときに使う GPU の番号",
    ),
    text(
        "strict_gpu",
        None,
        "CPU に処理が回るノードがあれば失敗にする（Core ML は内部で CPU を使うことがある）",
    ),
    text("threads", Some("数"), "CPU のスレッド数"),
    Text {
        choices: &[
            ("gpu", "CPU ＋ GPU"),
            ("all", "CPU ＋ GPU ＋ Neural Engine"),
            ("ane", "CPU ＋ Neural Engine"),
            ("cpu", "CPU だけ（比較用）"),
        ],
        ..text(
            "coreml_units",
            Some("範囲"),
            "Core ML が使ってよい装置（macOS で --device が coreml か auto のとき）",
        )
    },
    text(
        "model",
        Some("ファイル"),
        "Kim Vocal 2 のモデル。省くと、作業フォルダの models/kim-vocal-2.onnx があればそれ、なければデータディレクトリのもの（utanuki setup が置く場所）",
    ),
    text(
        "leapxe_model",
        Some("フォルダ"),
        "手元で変換した BS-RoFormer Leap Xe のモデルのフォルダ（scripts/convert-leapxe.py で作る。ダウンロードはできない）。省くと、作業フォルダの models/leapxe があればそれ、なければデータディレクトリのもの",
    ),
    text(
        "runtime",
        Some("ファイル"),
        "使う ONNX Runtime ライブラリ。省くと ORT_DYLIB_PATH、次に utanuki setup が入れたもの",
    ),
    text(
        "profile",
        None,
        "ランタイムの記録を出力先に残す（ort0/、ort1/。読み込んだモデルごとに 1 つ）",
    ),
    text(
        "coreml_dir",
        Some("フォルダ"),
        "Core ML 用に変換したモデルとコンパイル結果の置き場所。省くと、モデルの隣の coreml/。初回はコンパイルに約 1.5 分と数 GB のメモリが要り、2 回目からは再利用する",
    ),
    text(
        "no_coreml_cache",
        None,
        "Core ML のコンパイル結果を保存しない",
    ),
];

const SETUP_ABOUT: &str = "このマシンを準備する（最初に一度）。ONNX Runtime と Kim Vocal 2 のモデル（約 464 MB）を取得し、SHA-256 で確かめてデータディレクトリに置く。何度実行してもよい";

/// Every argument of `utanuki setup` (but help), in Japanese.
const SETUP: &[Text] = &[
    Text {
        choices: &[
            ("auto", "macOS では coreml、それ以外では cpu"),
            ("cpu", "CPU 版"),
            ("coreml", "Core ML 版（macOS）"),
            (
                "cuda",
                "CUDA 版（NVIDIA の GPU。ドライバ・CUDA・cuDNN が要る）",
            ),
            (
                "directml",
                "DirectML 版（ダウンロードできないので、手で入れて --runtime で渡す）",
            ),
        ],
        ..text("backend", Some("種類"), "入れるランタイム")
    },
    text(
        "check",
        None,
        "何もダウンロードせず、ランタイムとモデルの場所、ランタイムをどこで見つけたか、使えるバックエンドを表示する",
    ),
];

/// `command` with its help in Japanese.
pub fn localize(command: Command) -> Command {
    let command = command
        .about("曲をボーカルと伴奏に分ける（すべて手元で処理）")
        .override_usage(USAGE)
        .help_template(TEMPLATE)
        .after_help(ENVIRONMENT)
        .subcommand_help_heading("コマンド")
        .mut_subcommand("setup", |setup| {
            apply(
                setup
                    .about(SETUP_ABOUT)
                    .long_about(SETUP_ABOUT)
                    .help_template(TEMPLATE)
                    .override_usage("utanuki setup [オプション]"),
                SETUP,
            )
        });
    apply(command, ROOT).disable_version_flag(true).arg(builtin(
        "version",
        'V',
        ArgAction::Version,
        "バージョンを表示する",
    ))
}

/// clap adds help and version only when it builds the command, and arguments must not change after
/// that (its lookup of option names is fixed by then), so Japanese help replaces them instead.
fn builtin(id: &'static str, short: char, action: ArgAction, help: &'static str) -> Arg {
    Arg::new(id)
        .short(short)
        .long(id)
        .action(action)
        .help(help)
        .help_heading("オプション")
}

/// The texts in place, then help. Help lists headings in the order their first argument comes, and
/// `mut_arg` moves an argument to the end, so the order of the table is the order of help.
fn apply(command: Command, texts: &[Text]) -> Command {
    texts
        .iter()
        .fold(command, |command, t| {
            command.mut_arg(t.id, |arg| describe(arg, t))
        })
        .disable_help_flag(true)
        .arg(builtin(
            "help",
            'h',
            ArgAction::Help,
            "ヘルプを表示する（-h で要約）",
        ))
}

fn heading(arg: &Arg) -> &'static str {
    match arg.get_help_heading() {
        Some(en) => {
            HEADINGS
                .iter()
                .find(|(e, _)| *e == en)
                .unwrap_or_else(|| panic!("no Japanese for the heading {en}"))
                .1
        }
        None if arg.is_positional() => "引数",
        None => "オプション",
    }
}

fn describe(arg: Arg, t: &Text) -> Arg {
    let mut help = t.help.to_string();
    let heading = heading(&arg);
    // Flags take no value, so they have no default or choices to show, and clap refuses to hide
    // what they do not have.
    let arg = if arg.get_action().takes_values() {
        if let Some(default) = arg.get_default_values().first() {
            help.push_str(&format!("（既定: {}）", default.to_string_lossy()));
        }
        for value in arg.get_possible_values() {
            let name = value.get_name();
            let said = t
                .choices
                .iter()
                .find(|(n, _)| *n == name)
                .map_or("", |c| c.1);
            help.push_str(&format!("\n  {name:<9} {said}"));
        }
        arg.hide_default_value(true).hide_possible_values(true)
    } else {
        arg
    };
    // Both -h and --help show this text; the long one from the doc comments is dropped.
    let arg = arg.help(help).long_help(None).help_heading(heading);
    match t.value_name {
        Some(name) => arg.value_name(name),
        None => arg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    /// Every argument and every choice has Japanese help, and every Japanese entry is an argument.
    fn covered(command: &Command, texts: &[Text]) {
        for arg in command.get_arguments() {
            let id = arg.get_id().as_str();
            if ["help", "version"].contains(&id) {
                continue;
            }
            let t = texts
                .iter()
                .find(|t| t.id == id)
                .unwrap_or_else(|| panic!("no Japanese help for {id}"));
            let choices = if arg.get_action().takes_values() {
                arg.get_possible_values()
            } else {
                Vec::new() // a flag's true/false
            };
            for value in choices {
                assert!(
                    t.choices.iter().any(|(n, _)| *n == value.get_name()),
                    "no Japanese help for {id}={}",
                    value.get_name()
                );
            }
            heading(arg);
        }
        for t in texts {
            assert!(
                command.get_arguments().any(|a| a.get_id() == t.id),
                "Japanese help for {} which is not an argument",
                t.id
            );
        }
    }

    #[test]
    fn every_argument_choice_and_heading_has_japanese_help() {
        let command = crate::Cli::command();
        covered(&command, ROOT);
        covered(command.find_subcommand("setup").unwrap(), SETUP);
    }

    #[test]
    fn japanese_help_reads_defaults_from_the_arguments() {
        let mut command = localize(crate::Cli::command());
        let help = command.render_long_help().to_string();
        assert!(help.contains("（既定: auto）"), "{help}");
        assert!(help.contains("（既定: 0.15）"), "{help}");
        for english in [
            "Usage:",
            "Options:",
            "Arguments:",
            "Possible values",
            "[default:",
            "Print",
        ] {
            assert!(!help.contains(english), "{english} in:\n{help}");
        }
    }
}
