//! What the engine tells people, in Japanese and English: the errors they can act on (a file that
//! will not open, a missing or wrong model or runtime, an out-of-range option, a failed download)
//! and the status lines of a run. Each message is written in both languages side by side, so one
//! cannot be added without the other. Internal inconsistencies (a malformed graph, an unexpected
//! tensor shape) stay in English for whoever investigates them, and so do the details that
//! libraries and the OS append to an error.
//!
//! The engine does not translate: it hands out [`Message`] values (in errors and through
//! [`crate::Reporter`]), and the front end picks the language where it shows them, with
//! [`Message::text`] or, for an error, [`describe`].

use crate::model::Spec;
use std::{error::Error, fmt, path::PathBuf};

/// The language of the messages a front end shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    Ja,
    #[default]
    En,
}

/// The language Windows shows its interface in, for this user.
#[cfg(windows)]
fn os_ui_language() -> Option<u16> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    // SAFETY: takes no arguments and only reads the user's setting.
    Some(unsafe { GetUserDefaultUILanguage() })
}

/// Other systems say their language through the locale variables only.
#[cfg(not(windows))]
fn os_ui_language() -> Option<u16> {
    None
}

impl Lang {
    /// The language of the locale in the environment: the first non-empty of `LC_ALL`,
    /// `LC_MESSAGES` and `LANG` (the POSIX order), Japanese when it starts with `ja`, otherwise
    /// English (including `C` and `POSIX`). When none is set, as is usual on Windows, the
    /// language Windows shows its own interface in decides; elsewhere it is English.
    pub fn from_env() -> Self {
        Self::from_vars(|name| std::env::var(name).ok(), os_ui_language)
    }

    /// `os` gives the operating system's UI language as a Windows language ID, if it has one.
    fn from_vars(var: impl Fn(&str) -> Option<String>, os: impl FnOnce() -> Option<u16>) -> Self {
        match ["LC_ALL", "LC_MESSAGES", "LANG"]
            .into_iter()
            .filter_map(var)
            .find(|v| !v.is_empty())
        {
            Some(v) if v.starts_with("ja") => Self::Ja,
            Some(_) => Self::En,
            // The low 10 bits of a language ID are the primary language; 0x11 is Japanese.
            None if os().is_some_and(|id| id & 0x3ff == 0x11) => Self::Ja,
            None => Self::En,
        }
    }

    /// `ja` in Japanese, `en` in English.
    pub fn pick<T>(self, ja: T, en: T) -> T {
        match self {
            Self::Ja => ja,
            Self::En => en,
        }
    }
}

/// One message, with what it mentions. Shown in English by `Display`; [`Message::text`] picks the
/// language. Errors carry it (see [`describe`]) and [`crate::Reporter`] receives it, so the front end
/// chooses the language where it shows the message.
pub enum Message {
    // Audio files.
    OpenAudio(PathBuf),
    ReadFormat(PathBuf),
    NoAudioTrack,
    DecodeAudio,
    MonoStereoOnly,
    FormatChanged,
    NonfiniteInput,
    EmptyAudio,
    EmptyAudioOrRate,
    // The data directory.
    HomeNotSet(&'static str),
    // Options and the run.
    ThreadsPositive,
    GpuIdNonnegative,
    OverlapRange,
    KimWeightRange,
    OutputExists(PathBuf),
    KimOnly(PathBuf),
    Input {
        duration: String,
        rate: u32,
        channels: usize,
        /// Each model's name, ensemble weight and chunk count.
        models: Vec<(&'static str, f32, usize)>,
    },
    Loading {
        label: String,
        may_compile: bool,
    },
    Ready {
        label: String,
        device: &'static str,
        seconds: f64,
    },
    NoGpuNodes,
    ProviderEvents {
        label: String,
        events: String,
        share: String,
    },
    CoreMlScheduling,
    Saved {
        output: PathBuf,
        total: String,
    },
    // Models.
    OpenModel(&'static Spec, PathBuf),
    ModelMismatch(&'static Spec, PathBuf),
    ManifestMismatch(&'static Spec, PathBuf),
    MalformedManifest,
    UnexpectedManifestFiles(&'static Spec),
    SplitFileMismatch(&'static Spec, PathBuf),
    NotDownloadable(&'static Spec),
    Verifying(&'static str),
    ModelCached,
    ModelRedownload(&'static Spec, PathBuf),
    ModelSaved(PathBuf),
    PreparingCoreMl(&'static str),
    Selected {
        name: &'static str,
        requested: &'static str,
        selected: &'static str,
    },
    StrictGpuNeedsGpu,
    DeviceUnavailable(&'static str),
    CoreMlCacheDisabled,
    LoadModel(PathBuf),
    // The runtime.
    RuntimeNotFound,
    RuntimeLibraryMissing(PathBuf),
    RuntimeDestinationExists(PathBuf),
    DirectMlNotPublished,
    ChooseBackend,
    UnsupportedPlatform,
    NoMatchingWheel,
    WheelNotPinned(String),
    IndexDigestDiffers(String),
    VerifyingRuntime,
    RuntimeChecksum,
    NoStandaloneLibrary,
}

/// The Japanese counterpart of [`Spec::how_to_get`], chosen by how the model is got: downloaded by
/// `utanuki setup`, or converted locally.
fn how_to_get_ja(spec: &Spec) -> &'static str {
    if spec.url.is_some() {
        "`utanuki setup` を実行してダウンロードしてください（別の場所を使うなら、UTANUKI_HOME を設定するか --model を渡してください）"
    } else {
        "scripts/convert-leapxe.py で手元で変換してください"
    }
}

impl Message {
    /// The message in `lang`.
    pub fn text(&self, lang: Lang) -> String {
        use Message::*;
        let (ja, en) = match self {
            OpenAudio(p) => (
                format!("{} を開けません", p.display()),
                format!("Opening {}", p.display()),
            ),
            ReadFormat(p) => (
                format!("{} の音声の形式を読み取れません", p.display()),
                format!("Reading the audio format of {}", p.display()),
            ),
            NoAudioTrack => ("音声のトラックがありません".into(), "No audio track".into()),
            DecodeAudio => (
                "音声を読み取れません".into(),
                "Decoding audio packet".into(),
            ),
            MonoStereoOnly => (
                "扱えるのはモノラルかステレオの音声だけです".into(),
                "Only mono/stereo inputs are supported".into(),
            ),
            FormatChanged => (
                "音声の形式が途中で変わっています".into(),
                "Audio format changed mid-stream".into(),
            ),
            NonfiniteInput => (
                "音声に数値でないサンプル（NaN や無限大）が含まれています".into(),
                "Input contains nonfinite samples".into(),
            ),
            EmptyAudio => ("音声が空です".into(), "Empty audio".into()),
            EmptyAudioOrRate => (
                "音声が空か、サンプリングレートが不正です".into(),
                "Empty audio or invalid rate".into(),
            ),
            HomeNotSet(var) => (
                format!("{var} が設定されていません。UTANUKI_HOME を設定してください"),
                format!("{var} is not set; set UTANUKI_HOME"),
            ),
            ThreadsPositive => (
                "--threads は 1 以上にしてください".into(),
                "--threads must be positive".into(),
            ),
            GpuIdNonnegative => (
                "--gpu-id は 0 以上にしてください".into(),
                "--gpu-id must be nonnegative".into(),
            ),
            OverlapRange => (
                "--overlap は 0〜0.875 にしてください".into(),
                "--overlap must be 0..=0.875".into(),
            ),
            KimWeightRange => (
                "--kim-weight は 0〜1 にしてください".into(),
                "--kim-weight must be 0..=1".into(),
            ),
            OutputExists(p) => (
                format!(
                    "出力先がすでにあります: {}。新しいフォルダを選んでください",
                    p.display()
                ),
                format!("Output exists: {}; select a new directory", p.display()),
            ),
            KimOnly(p) => (
                format!(
                    "Kim Vocal 2 だけを使います。{} が見つかりません（より正確なアンサンブルは scripts/convert-leapxe.py を参照）",
                    p.display()
                ),
                format!(
                    "Using Kim Vocal 2 only; {} not found (see scripts/convert-leapxe.py for the more accurate ensemble)",
                    p.display()
                ),
            ),
            Input {
                duration,
                rate,
                channels,
                models,
            } => {
                let list = |each: fn(&str, f32, usize) -> String| {
                    models
                        .iter()
                        .map(|&(name, weight, chunks)| each(name, weight, chunks))
                        .collect::<Vec<_>>()
                        .join(" + ")
                };
                (
                    format!(
                        "入力: {duration}、{rate} Hz、{channels} ch。{}",
                        list(|name, weight, chunks| format!(
                            "{name} x{weight:.2}（{chunks} チャンク）"
                        ))
                    ),
                    format!(
                        "Input: {duration}, {rate} Hz, {channels} ch; {}",
                        list(|name, weight, chunks| format!(
                            "{name} x{weight:.2} ({chunks} chunks)"
                        ))
                    ),
                )
            }
            Loading { label, may_compile } => (
                format!(
                    "{label}: 読み込み中{}",
                    if *may_compile {
                        "（初めての Core ML ではモデルをコンパイルするので、数分かかることがあります）"
                    } else {
                        ""
                    }
                ),
                format!(
                    "{label}: loading{}",
                    if *may_compile {
                        " (the first Core ML run compiles the model and can take minutes)"
                    } else {
                        ""
                    }
                ),
            ),
            Ready {
                label,
                device,
                seconds,
            } => (
                format!("{label}: {device} で準備できました（{seconds:.1} 秒）"),
                format!("{label}: ready on {device} in {seconds:.1}s"),
            ),
            NoGpuNodes => (
                "GPU のプロバイダを選びましたが、GPU で実行されたノードがありません。出力は保存していません。--device cpu を明示して試してください".into(),
                "GPU provider selected but no GPU-provider nodes executed; no output saved. Try --device cpu explicitly".into(),
            ),
            ProviderEvents {
                label,
                events,
                share,
            } => (
                format!("{label}: プロバイダごとの実行イベント: {events}。時間の割合: {share}"),
                format!("{label}: executed provider events: {events}; time share: {share}"),
            ),
            CoreMlScheduling => (
                "Core ML に割り当てたノードの中のスケジューリングは Apple が決めます。トレースは GPU だけで実行したことの証明にはなりません。".into(),
                "Core ML scheduling within an assigned node is controlled by Apple; the trace does not prove exclusive GPU execution.".into(),
            ),
            Saved { output, total } => (
                format!("{} に保存しました（合計 {total}）", output.display()),
                format!("Saved {} ({total} total)", output.display()),
            ),
            OpenModel(spec, p) => (
                format!(
                    "{} のモデル {} を開けません。{}",
                    spec.name,
                    p.display(),
                    how_to_get_ja(spec)
                ),
                format!(
                    "Open {} model {}; {}",
                    spec.name,
                    p.display(),
                    spec.how_to_get
                ),
            ),
            ModelMismatch(spec, p) => (
                format!(
                    "{} のモデル {} の SHA-256 が、固定した ONNX グラフと一致しません。{}",
                    spec.name,
                    p.display(),
                    how_to_get_ja(spec)
                ),
                format!(
                    "{} SHA-256 mismatch for {}; expected the pinned ONNX graph; {}",
                    spec.name,
                    p.display(),
                    spec.how_to_get
                ),
            ),
            ManifestMismatch(spec, p) => (
                format!(
                    "{} の {} にある manifest の SHA-256 が、固定した変換と一致しません",
                    spec.name,
                    p.display()
                ),
                format!(
                    "{} manifest SHA-256 mismatch in {}; expected the pinned conversion",
                    spec.name,
                    p.display()
                ),
            ),
            MalformedManifest => (
                "manifest の行の形式が正しくありません".into(),
                "Malformed manifest line".into(),
            ),
            UnexpectedManifestFiles(spec) => (
                format!("{} の manifest に想定と違うファイルがあります", spec.name),
                format!("Unexpected files in {} manifest", spec.name),
            ),
            SplitFileMismatch(spec, p) => (
                format!("{} の {} の SHA-256 が一致しません", spec.name, p.display()),
                format!("{} SHA-256 mismatch for {}", spec.name, p.display()),
            ),
            NotDownloadable(spec) => (
                format!(
                    "{} はダウンロードできません。{}",
                    spec.name,
                    how_to_get_ja(spec)
                ),
                format!("{} is not downloadable; {}", spec.name, spec.how_to_get),
            ),
            Verifying(name) => (format!("{name} を検証中"), format!("Verifying {name}")),
            ModelCached => (
                "モデルは取得済みで、検証も通りました".into(),
                "Model already cached and verified".into(),
            ),
            ModelRedownload(spec, p) => (
                format!(
                    "{} の {} が検証に通らないので、もう一度ダウンロードします",
                    p.display(),
                    spec.name
                ),
                format!(
                    "{} at {} failed verification; downloading it again",
                    spec.name,
                    p.display()
                ),
            ),
            ModelSaved(p) => (
                format!("検証したモデルを保存しました: {}", p.display()),
                format!("Saved verified model: {}", p.display()),
            ),
            PreparingCoreMl(name) => (
                format!("{name} の Core ML 用グラフを用意しています（ReduceL2 -> Sqrt(ReduceSum(x*x))）"),
                format!("Preparing Core ML graph for {name} (ReduceL2 -> Sqrt(ReduceSum(x*x)))"),
            ),
            Selected {
                name,
                requested,
                selected,
            } => (
                format!("{name}: 指定 {requested}、選択 {selected}（GPU で実行したかはランタイムのプロファイルで確かめます）"),
                format!("{name}: requested {requested}, selected {selected} (GPU execution is checked from the runtime profile)"),
            ),
            StrictGpuNeedsGpu => (
                "--strict-gpu には使える GPU のプロバイダが必要です".into(),
                "--strict-gpu needs an available GPU provider".into(),
            ),
            DeviceUnavailable(device) => (
                format!("この ONNX Runtime では {device} を使えません。対応する GPU 用のランタイムを入れるか、--device cpu を明示してください"),
                format!("{device} is unavailable in this ONNX Runtime build. Install the matching GPU runtime or explicitly select --device cpu"),
            ),
            CoreMlCacheDisabled => (
                "Core ML のキャッシュが無効です。読み込むたびにグラフをコンパイルします（遅くなります）".into(),
                "Core ML cache disabled: the graph is compiled on every load (slow)".into(),
            ),
            LoadModel(p) => (
                format!("{} の読み込みか実行プロバイダの登録に失敗しました", p.display()),
                format!("Load {} / register execution provider", p.display()),
            ),
            RuntimeNotFound => (
                "ONNX Runtime が見つかりません。`utanuki setup` を実行するか、--runtime /path/to/libonnxruntime を渡すか、ORT_DYLIB_PATH を設定してください".into(),
                "ONNX Runtime not found: run `utanuki setup`, or pass --runtime /path/to/libonnxruntime or set ORT_DYLIB_PATH".into(),
            ),
            RuntimeLibraryMissing(p) => (
                format!("ランタイムのライブラリが見つかりません: {}", p.display()),
                format!("Runtime library not found: {}", p.display()),
            ),
            RuntimeDestinationExists(p) => (
                format!("ランタイムの置き場所がすでにあります: {}", p.display()),
                format!("Runtime destination exists: {}", p.display()),
            ),
            DirectMlNotPublished => (
                "onnxruntime-directml 1.32.0 は PyPI に公開されていません（最後の公開は 1.24.4）。DirectML 版の ONNX Runtime を手で入れて --runtime を渡してください".into(),
                "onnxruntime-directml 1.32.0 is not published on PyPI (its last release is 1.24.4). \
                 Install a DirectML build of ONNX Runtime manually and pass --runtime"
                    .into(),
            ),
            ChooseBackend => (
                "cpu、coreml、cuda、directml のどれかを選んでください".into(),
                "Choose cpu, coreml, cuda or directml".into(),
            ),
            UnsupportedPlatform => (
                "このプラットフォームに合う ONNX Runtime を手で入れてください".into(),
                "Install a compatible ONNX Runtime manually for this platform".into(),
            ),
            NoMatchingWheel => (
                "固定した版に合うランタイムの wheel がありません。手で入れたライブラリを --runtime で渡してください".into(),
                "No matching vendor runtime wheel at pinned version; use --runtime with a manually installed library".into(),
            ),
            WheelNotPinned(file) => (
                format!("wheel {file} は固定した一覧にありません。手で入れたライブラリを --runtime で渡してください"),
                format!("Wheel {file} is not in the pinned list; use --runtime with a manually installed library"),
            ),
            IndexDigestDiffers(file) => (
                format!("{file} のインデックスのダイジェストが、固定したダイジェストと違います"),
                format!("Index digest for {file} differs from the pinned digest"),
            ),
            VerifyingRuntime => (
                "ONNX Runtime を検証して展開しています".into(),
                "Verifying and unpacking ONNX Runtime".into(),
            ),
            RuntimeChecksum => (
                "ランタイムの wheel のチェックサムが一致しません".into(),
                "Runtime wheel checksum mismatch".into(),
            ),
            NoStandaloneLibrary => (
                "ダウンロードしたパッケージに、このプラットフォーム用の単体のランタイムライブラリがありません".into(),
                "Vendor package contains no standalone runtime library for this platform".into(),
            ),
        };
        lang.pick(ja, en)
    }
}

impl fmt::Display for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text(Lang::En))
    }
}

impl fmt::Debug for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Message({self})")
    }
}

impl Error for Message {}

/// A [`Message`] explaining the error under it. anyhow's `context` would hide the message from
/// [`describe`] (a context layer cannot be downcast from the error chain), so the engine wraps
/// errors in this instead; it shows only the message and leaves the cause to the chain. A message
/// raised on its own (`bail!(Message::…)`, `ensure!(…, Message::…)`) is the error itself.
#[derive(Debug)]
pub(crate) struct Explained {
    message: Message,
    source: Option<anyhow::Error>,
}

impl fmt::Display for Explained {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}

impl Error for Explained {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        // `as_ref` is the error itself, not an anyhow wrapper, so `describe` can downcast it.
        self.source.as_ref().map(|e| e.as_ref() as _)
    }
}

/// `explain` is to [`Explained`] what `with_context` is to anyhow's context.
pub(crate) trait Explain<T> {
    fn explain(self, message: impl FnOnce() -> Message) -> anyhow::Result<T>;
}

fn explained(message: Message, source: Option<anyhow::Error>) -> anyhow::Error {
    Explained { message, source }.into()
}

impl<T, E: Into<anyhow::Error>> Explain<T> for Result<T, E> {
    fn explain(self, message: impl FnOnce() -> Message) -> anyhow::Result<T> {
        self.map_err(|e| explained(message(), Some(e.into())))
    }
}

impl<T> Explain<T> for Option<T> {
    fn explain(self, message: impl FnOnce() -> Message) -> anyhow::Result<T> {
        self.ok_or_else(|| explained(message(), None))
    }
}

/// An error as `{e:#}` shows it (each cause after `: `), with the engine's messages in `lang`.
/// What libraries and the OS say stays as they wrote it.
pub fn describe(err: &anyhow::Error, lang: Lang) -> String {
    err.chain()
        .map(|e| {
            if let Some(m) = e.downcast_ref::<Message>() {
                m.text(lang)
            } else if let Some(x) = e.downcast_ref::<Explained>() {
                x.message.text(lang)
            } else {
                e.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(": ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{KIM, LEAPXE};

    /// The language for these locale variables and this OS UI language (a Windows language ID).
    fn lang_with(vars: &[(&str, &str)], os: Option<u16>) -> Lang {
        Lang::from_vars(
            |name| {
                vars.iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, v)| v.to_string())
            },
            || os,
        )
    }

    #[test]
    fn without_locale_variables_the_os_ui_language_decides() {
        const JA_JP: u16 = 0x0411;
        const EN_US: u16 = 0x0409;
        assert_eq!(lang_with(&[], Some(JA_JP)), Lang::Ja);
        assert_eq!(
            lang_with(&[("LC_ALL", ""), ("LANG", "")], Some(JA_JP)),
            Lang::Ja
        );
        assert_eq!(lang_with(&[], Some(EN_US)), Lang::En);
        assert_eq!(lang_with(&[], None), Lang::En);
    }

    #[test]
    fn locale_variables_win_over_the_os_without_asking_it() {
        let lang = Lang::from_vars(
            |name| (name == "LANG").then(|| "en_US.UTF-8".to_string()),
            || unreachable!("the OS was asked although LANG is set"),
        );
        assert_eq!(lang, Lang::En);
    }

    #[test]
    fn the_locale_comes_from_lc_all_then_lc_messages_then_lang() {
        let lang = |vars: &[(&str, &str)]| lang_with(vars, None);
        assert_eq!(lang(&[]), Lang::En);
        assert_eq!(lang(&[("LANG", "ja_JP.UTF-8")]), Lang::Ja);
        assert_eq!(lang(&[("LANG", "en_US.UTF-8")]), Lang::En);
        assert_eq!(lang(&[("LANG", "C")]), Lang::En);
        assert_eq!(lang(&[("LC_ALL", "C"), ("LANG", "ja_JP.UTF-8")]), Lang::En);
        assert_eq!(
            lang(&[("LC_MESSAGES", "ja_JP.UTF-8"), ("LANG", "en_US.UTF-8")]),
            Lang::Ja
        );
        assert_eq!(lang(&[("LC_ALL", ""), ("LANG", "ja")]), Lang::Ja);
    }

    /// One of every message.
    fn every_message() -> Vec<Message> {
        use Message::*;
        let p = || PathBuf::from("song.wav");
        vec![
            OpenAudio(p()),
            ReadFormat(p()),
            NoAudioTrack,
            DecodeAudio,
            MonoStereoOnly,
            FormatChanged,
            NonfiniteInput,
            EmptyAudio,
            EmptyAudioOrRate,
            HomeNotSet("HOME"),
            ThreadsPositive,
            GpuIdNonnegative,
            OverlapRange,
            KimWeightRange,
            OutputExists(p()),
            KimOnly(p()),
            Input {
                duration: "3m05s".into(),
                rate: 44100,
                channels: 2,
                models: vec![("Kim Vocal 2", 0.15, 3), ("BS-RoFormer Leap Xe", 0.85, 2)],
            },
            Loading {
                label: "[1/1] Kim Vocal 2".into(),
                may_compile: true,
            },
            Ready {
                label: "[1/1] Kim Vocal 2".into(),
                device: "coreml",
                seconds: 1.5,
            },
            NoGpuNodes,
            ProviderEvents {
                label: "[1/1] Kim Vocal 2".into(),
                events: "{}".into(),
                share: "{}".into(),
            },
            CoreMlScheduling,
            Saved {
                output: p(),
                total: "42s".into(),
            },
            OpenModel(&KIM, p()),
            OpenModel(&LEAPXE, p()),
            ModelMismatch(&KIM, p()),
            ManifestMismatch(&LEAPXE, p()),
            MalformedManifest,
            UnexpectedManifestFiles(&LEAPXE),
            SplitFileMismatch(&LEAPXE, p()),
            NotDownloadable(&LEAPXE),
            Verifying("Kim Vocal 2"),
            ModelCached,
            ModelRedownload(&KIM, p()),
            ModelSaved(p()),
            PreparingCoreMl("Kim Vocal 2"),
            Selected {
                name: "Kim Vocal 2",
                requested: "auto",
                selected: "coreml",
            },
            StrictGpuNeedsGpu,
            DeviceUnavailable("cuda"),
            CoreMlCacheDisabled,
            LoadModel(p()),
            RuntimeNotFound,
            RuntimeLibraryMissing(p()),
            RuntimeDestinationExists(p()),
            DirectMlNotPublished,
            ChooseBackend,
            UnsupportedPlatform,
            NoMatchingWheel,
            WheelNotPinned("x.whl".into()),
            IndexDigestDiffers("x.whl".into()),
            VerifyingRuntime,
            RuntimeChecksum,
            NoStandaloneLibrary,
        ]
    }

    #[test]
    fn the_japanese_hint_says_how_each_model_is_got() {
        // The Japanese hint is chosen by whether the model is downloadable; keep it in step with
        // each model's English one.
        for (spec, words) in [
            (&KIM, &["utanuki setup", "UTANUKI_HOME", "--model"][..]),
            (&LEAPXE, &["convert-leapxe.py"][..]),
        ] {
            for word in words {
                assert!(spec.how_to_get.contains(word), "{}", spec.how_to_get);
                assert!(
                    how_to_get_ja(spec).contains(word),
                    "{}",
                    how_to_get_ja(spec)
                );
            }
        }
    }

    #[test]
    fn describe_finds_messages_at_every_depth_of_the_chain() {
        use anyhow::Context;
        let os = || std::io::Error::new(std::io::ErrorKind::NotFound, "os says no");
        // An explained OS error, explained again, with an English-only context on top.
        let inner: anyhow::Result<()> =
            Err(os()).explain(|| Message::OpenAudio(PathBuf::from("a.wav")));
        let err = inner
            .explain(|| Message::ReadFormat(PathBuf::from("a.wav")))
            .context("internal detail")
            .unwrap_err();
        assert_eq!(
            describe(&err, Lang::Ja),
            "internal detail: a.wav の音声の形式を読み取れません: a.wav を開けません: os says no"
        );
        // English is exactly what anyhow shows.
        assert_eq!(describe(&err, Lang::En), format!("{err:#}"));
        // A message raised on its own (bail!, ensure!) and a missing value.
        let err = anyhow::Error::from(Message::ThreadsPositive);
        assert_eq!(
            describe(&err, Lang::Ja),
            "--threads は 1 以上にしてください"
        );
        let err = None::<()>.explain(|| Message::NoAudioTrack).unwrap_err();
        assert_eq!(describe(&err, Lang::Ja), "音声のトラックがありません");
        assert_eq!(format!("{err:#}"), "No audio track");
    }

    #[test]
    fn every_message_is_in_japanese_and_english() {
        for m in every_message() {
            let (ja, en) = (m.text(Lang::Ja), m.text(Lang::En));
            assert!(!ja.trim().is_empty() && !en.trim().is_empty());
            assert_ne!(ja, en);
            assert!(
                ja.chars().any(|c| ('\u{3040}'..='\u{30ff}').contains(&c)
                    || ('\u{4e00}'..='\u{9fff}').contains(&c)),
                "not Japanese: {ja}"
            );
            assert!(en.is_ascii(), "not English: {en}");
        }
    }
}
