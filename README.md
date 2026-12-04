# utanuki

**Rust製のローカル音源分離CLI。歌入りの音源からボーカルと伴奏を出力します。**
Kim Vocal 2 (Mel-Band RoFormer)、または Kim 0.15 + BS-RoFormer Leap Xe 0.85 のアンサンブル + ONNX Runtime。
利用時にPython/PyTorchは不要です。
音源はアップロードしません。モデル取得後はオフラインで使えます。
旧名は YAVI（コマンド `yavi`）です。
紹介ページ: https://otiai10.com/utanuki/ ・ ビルド済みバイナリ: [Releases](https://github.com/otiai10/utanuki/releases)

Cargo workspace で、分離エンジンと画面側を分けています。

- `core/` — 分離エンジン（crate `utanuki-core`）。音声の読み書き、STFT、モデル実行、アンサンブル。
- `command/` — コマンドライン版（crate・コマンド `utanuki`）。

## Build and run

Rust stable、ONNX Runtime 1.32以上の共有ライブラリ、約464MBのモデルが必要です。
ONNX RuntimeはC/C++製です。アプリと音声処理はRustですが、完全なpure Rustではありません。

```sh
git clone https://github.com/otiai10/utanuki.git
cd utanuki
cargo build --release --locked
./target/release/utanuki setup        # マシンごとに一度。ランタイムとモデルを取得
./target/release/utanuki song.wav -o result
```

`make install`（中身は `cargo install --path command --locked`）で `utanuki` をPATHに配置できます。`make` だけで、ほかの手順（`build`・`test`・`lint`・`uninstall`・`desktop`・`dev`）の一覧が出ます。

`utanuki setup` は ONNX Runtime とモデル（約464MB）を、ホームディレクトリの `~/.utanuki/` に取得します（Windowsは `%USERPROFILE%\.utanuki\`）。
一度済ませれば、どのディレクトリからでも `utanuki song.wav` で動きます。再実行しても、取得済みなら検証だけして終わります。
デスクトップアプリも同じ場所を使います。

環境変数 `UTANUKI_HOME` で場所を変えられます。中身は `runtime/` と `models/` です。

ランタイムは既定（`--backend auto`）で、MacならCore ML対応版、それ以外はCPU版を入れます。
NVIDIA GPUを使うなら `utanuki setup --backend cuda` です（CUDA・DirectMLは未検証。[GPU](#gpu)参照）。
別のバックエンドで再実行すると、新しいランタイムを取得してから入れ替えます。

探す順番:

- ランタイム: `--runtime` → 環境変数 `ORT_DYLIB_PATH` → `setup` が入れたもの
- モデル: `--model` / `--leapxe-model` → 作業ディレクトリの `models/kim-vocal-2.onnx` / `models/leapxe`（あれば） → データディレクトリの `models/`

作業ディレクトリの `models/` を優先するのは、`setup` 以前の配置（とその隣のCore MLキャッシュ）をそのまま使えるようにするためです。
置き場所を変えたいときは、環境変数 `UTANUKI_HOME` でデータディレクトリを指定します。ランタイムやモデルを自分で用意した場合は `--runtime` / `--model` で指します。
`utanuki setup --check` は何も取得せずに、データディレクトリ、使われるランタイムとその出どころ、モデルの場所、そのランタイムで使えるバックエンドを表示します。

`setup` はMicrosoftのPyPI配布wheelからネイティブ共有ライブラリだけを抽出します。
Pythonのインストール・起動はしません。wheelのSHA-256はバイナリに固定した値で検証し、出典を保存します。
該当OS/アーキテクチャ/バックエンドの1.32.0パッケージがない場合は、手動導入を案内して停止します。
ONNX Runtimeのテレメトリは常に無効化します。`--help` と `--version` はランタイムなしで動きます。

### 高精度アンサンブル（Leap Xe、ローカル変換）

データディレクトリ（または作業ディレクトリ）の `models/leapxe/` があると既定（`--preset auto`）で Kim 0.15 + Leap Xe 0.85 の重み付き平均になります。
utanuki本体（重なり0.75）でMUSDB18-HQの45秒区間16曲を測ると、ボーカルSDRは Kim単体 12.09 dB、
Leap Xe単体 13.30 dB、この組み合わせで 13.32 dB。重み0.15は同じ16曲で選んだため楽観的な値です
（PyTorchで選んだ0.3は13.26 dB。[VALIDATION.md](VALIDATION.md)）。`--kim-weight 0.3` で以前の配合に戻せます。
Leap Xe の重みには利用条件の記載がないため、utanukiはダウンロード・同梱・再配布をしません。
自分の環境で一度だけ変換します（開発時のみPythonを使用。変換物は公開しないでください）。

```sh
# scripts/convert-leapxe.py 冒頭のURLから ckpt と yaml を DIR に取得してから
pip install torch==2.15.0 bs-roformer==0.3.10 rotary-embedding-torch==0.9.2 onnx==1.23.2 onnxruntime==1.32.0 einops==0.8.2 pyyaml numpy
# 出力先はデータディレクトリの models/leapxe（utanuki setup が最後に表示するパス）
python scripts/convert-leapxe.py DIR ~/.utanuki/models/leapxe   # 約1分、ピーク約6GB。結果のSHA-256はバイナリに固定
./target/release/utanuki song.wav -o result             # --preset kim|leapxe|ensemble、--kim-weight 0.15
```

Leap Xe は約20秒区切り（短くすると精度が落ちるため）で、グラフを34個（前処理、16層×時間/帯域、後処理）に
分けて順に実行します。各Transformerは固定バッチ（帯域6本、フレーム287個）ずつ処理するので、
メモリは区切り長ではなくバッチで決まります。1本のグラフではCPUで約17GB使い、Core MLではMacが落ちました。
Core MLでは同時に1つのグラフだけを読み込みます（読み込み済みのCore MLモデルは作業領域を保持するため）。
バッチは変換時に決まり、変換結果のSHA-256を固定しているため、利用時には変更できません。
`--strict-gpu` はLeap Xeでは使えません（一部ノードがCore ML非対応でCPUに回るため）。

| 2分58秒の曲（Apple Silicon、48GB、`--overlap 0.5` で計測。既定の0.75では約2倍） | 時間 | ピークメモリ（phys footprint） |
|---|---:|---:|
| アンサンブル CPU（`--threads 8`） | 15分26秒 | 5.9 GB |
| アンサンブル Core ML 初回（キャッシュなし。Kimと34グラフをコンパイル） | 7分27秒 | 8.1 GB |
| アンサンブル Core ML 2回目以降 | 4分47秒 | 4.2 GB |
| （参考）上記のうちKimの区間処理 Core ML | 33〜39秒 | — |

WAV、FLAC、MP3、OGG/Vorbis、AAC/M4A等をSymphoniaでデコードします。
全てのコーデック・コンテナの組み合わせを検証したわけではありません。
暗号化された音源、マルチチャンネル、空の音源には対応しません。

## GPU

既定の `--device auto` はランタイムで利用可能なCUDA、Core ML（Mac）、
DirectML（Windows）の順で選び、なければCPUを明示表示して使います。
「利用可能」はランタイムに含まれることを意味し、ドライバやハードウェアが正常な保証ではありません。
選択したGPUの初期化に失敗した場合は停止し、CPUへ黙って切り替えません。

| Hardware | Option | Runtime requirements |
|---|---|---|
| NVIDIA | `--device cuda --gpu-id 0` | CUDA EP付きONNX Runtime、互換NVIDIAドライバ・CUDA・cuDNN |
| Apple Silicon / Mac | `--device coreml` | Core ML EP付きONNX Runtime、対応macOS |
| Windows AMD / Intel / NVIDIA | `--device directml --gpu-id 0` | DirectML EP付きONNX Runtime、対応DX12 GPU |
| CPU | `--device cpu --threads 4` | CPU版ONNX Runtime |

```sh
# NVIDIA/Linux: compatible CUDA/cuDNN/driver installation required
utanuki setup --backend cuda
utanuki song.flac --device cuda --profile -o stems

# Mac: download the official macOS runtime, then inspect EP availability
utanuki setup
utanuki setup --check   # 使えるバックエンドを表示
utanuki song.wav --device coreml --profile -o stems   # 初回は約1.5分のコンパイル、以降はキャッシュ

# CPU fallbackを必要とするONNXノードがあれば停止
utanuki song.wav --device cuda --strict-gpu -o strict-stems
```

Windows/DirectMLは、1.32.0のDirectML版wheelがPyPIにないため `setup` では取得できません。
[ONNX Runtime公式](https://onnxruntime.ai/docs/install/) のDirectML対応ランタイムを入れ、`--runtime` で指定してください。
CPU版ライブラリを入れるだけではGPUは使えません。

Kimは同じ推論セッションを全区間で再利用し、固定長8秒の入力を順次GPUへ渡します。
アンサンブルでは2つのモデルを順に実行し、44.1kHzで混ぜてから元のサンプルレートに戻します。
重みを区間ごとに読み直しません。既定75%オーバーラップ（`--overlap 0.75`）、float32推論です。
音声デコード、リサンプル、STFT/iSTFT、WAV出力はCPUのRust処理です。
長い音源の全音声と結果はRAMに保持するため、長時間録音ではRAM使用量が増えます。

**GPU処理を検証可能にしています。** 実行プロファイルからプロバイダ別のノード実行回数と
累積時間を集計して表示・保存します。GPUを選択したのにGPUプロバイダの実行が0件なら失敗します。
一部ノードだけCPUに回ることは通常モードでは許容し、内訳を表示します。
`--strict-gpu` はONNX RuntimeのCPU EPへの委譲を禁止します。
Core ML内部でのCPU/GPUスケジューリングはAppleが決めるため、Core ML EPの実行を
「全演算がGPU上」とは解釈しません。初期設定はCPUAndGPU、MLProgramです。
プロバイダ時間はトレース上の累積イベント時間であり、GPU利用率や実時間の高速化率ではありません。

### Core ML（Mac）

Core ML EPは `ReduceL2` に未対応のため、`--device coreml` のときだけ、検証済みモデルから
`ReduceL2(x)` を `Sqrt(ReduceSum(x*x))` に置き換えたグラフをRustで生成します（数式上同一）。
生成物はSHA-256固定でモデルの隣の `coreml/`（`setup` で入れたならデータディレクトリの `models/coreml/`）に保存し、グラフ全体を1つのCore MLパーティションで実行します。

- 初回: グラフのコンパイルに約80秒、メモリ約9GB。結果を `coreml/<key>/<units>/`（約3.6GB）にキャッシュ。
- 2回目以降: 読み込み約1秒。2分58秒の曲がCPU 280秒に対し約37秒（Apple Silicon 1台での実測）。
- `--coreml-units gpu|all|ane|cpu`（既定gpu）。`all`（Neural Engine込み）は読み込みが遅く、速度向上なし。
- `--coreml-dir DIR` で保存先変更、`--no-coreml-cache` で毎回コンパイル。

**実機検証済みはLinux/CPU、macOS/CPU、macOS/Core MLです。CUDA・DirectMLは未検証です。**
GPU性能はモデルの対応演算、ドライバ、VRAM、ランタイムに依存します。

## Output

```text
result/
  vocals.wav
  instrumental.wav
  metadata.json
  ort0/ ort1/        # --profile指定時のみ（モデルごと、読み込んだグラフごとのトレース）
```

- 32bit float WAV。非可逆圧縮や自動音量正規化はしません。
- 入力のサンプルレート、長さ、モノラル/ステレオを維持します。
- 内部は44.1kHzステレオ。異なる入力はRustの帯域制限付きsincで変換します。
- 伴奏は「元の入力 − 推定ボーカル」。加算すると浮動小数点精度で原音に戻ります。
- 元がMP3の場合、既に失われた情報は復元できません。分離誤差や声・楽器の漏れは起こり得ます。
- float WAVは±1を超えるピークを保持します。再生・整数PCM変換時は必要に応じてゲインを下げてください。
- 出力先が存在すれば停止し、上書きしません。
- 進捗: 端末ではモデルごとのバー（`[1/2]`、区間数、経過時間、残り時間の目安）を表示します。
  Leap Xe はグラフ1つごとに進むので、1区間（Core MLで約13秒）の途中でも動きます。
  パイプやログへの出力では1区間ごとに1行出します。残り時間は実行中のモデルだけの見積もりです。
- `--overlap 0.75` が既定（各位置を4つの区間の重み付き平均で求める）。0〜0.875で変更できます。
  0.5より処理回数は2倍ですが、MUSDB 16曲の全曲でSDRが上がりました（[VALIDATION.md](VALIDATION.md)）。

## Model provenance

Model: [Kim Vocal 2 / KimberleyJSN](https://huggingface.co/KimberleyJSN/melbandroformer)

- Original checkpoint SHA-256: `87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e`
- ONNX graph: [audiojs/mel-roformer](https://huggingface.co/audiojs/mel-roformer)
- Revision: `c1aba02c00a0bee852d6754fe6ede8164f90a4b3`
- ONNX SHA-256: `adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef`
- Model graph interface: `mix_spec [1,4,1025,801]` → `stems_spec [1,4,1025,801]` (L real / L imag / R real / R imag)

ダウンロード・実行時にSHA-256を検証します。任意のONNXモデルをそのまま差し替える機能ではありません。
重みはfloat16で格納され、推論計算はfloat32です。元のfloat32重みとの差は丸め誤差を含みます。
時間方向のAttentionを分割するGPU向け変換版を採用し、巨大な一時テンソルを避けます。
STFT/iSTFTはRustFFTで実装。モデル提供元のPythonドライバは実行しません。
Python試作版に合わせ、追加のDC除去はせず、ゼロパディングと正規化Hann overlap-addを使用します。
そのためONNX配布元の既定ドライバと完全に同じ音声処理ではありません。

Model: [BS-RoFormer Leap Xe / unwa](https://huggingface.co/pcunwa/BS-Roformer-Leap)（vocals）

- Checkpoint `Xe/bs_leap_xe_voc.ckpt` at revision `4e47d6662ae82eaa8b4ac4329fe66099a843b48e`, SHA-256 `b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d`
- 利用条件の記載なし。変換は各自の環境で行い、変換物を配布しないこと。学習データは公表されていません。
- `scripts/convert-leapxe.py` の変換結果（`manifest.txt`）のSHA-256をバイナリに固定。同じ環境での再変換はバイト単位で一致しました。
- 推論はMSST（Music-Source-Separation-Training）の既定に合わせ、DC成分を0にし、iSTFTの長さを区切り長にそろえます。

## Desktop app

`desktop/` は同じエンジンを使うデスクトップアプリ（Tauri v2 + React、macOS / Windows）です。
初回セットアップ（ランタイムの種類を選べます）、曲のドラッグ＆ドロップ、分離のしかたの選択、モデルごとの進捗と残り時間、波形つきの試聴、Finder / エクスプローラーでの表示、設定（ライセンスと引用を含む）を画面から行えます。
画面は合意済みのモック `desktop/design/mock.html` に沿っています。
アプリの出力先は `~/Music/utanuki/`（Windowsは「ミュージック\utanuki」、設定で変更可）で、1回ごとに `{YYYYMMDD}_{HHmmss}_{曲名}/` を作ります。
左の「履歴」はこのフォルダの中身で、クリックすると結果を開き直せます（CLIは今まで通り曲の隣に `_stems` を作ります）。
画面は日本語と英語に対応し、OSの言語で初期表示を選びます。モデルはデータディレクトリだけから読み、作業ディレクトリの `models/` は見ません。
実行中の分離は止められません。Linux版のアプリはありません。

```sh
cd desktop
pnpm install
pnpm tauri dev            # 開発用に起動
pnpm tauri build          # .app / .dmg（Windowsは .msi / .exe）を作成
```

v0.5.0 からは、[リリース](https://github.com/otiai10/utanuki/releases/latest)に macOS（Apple Silicon）の .dmg と Windows のインストーラ（.exe）も並びます（署名なし。入れ方は[サイト](https://otiai10.com/utanuki/#desktop)）。

リポジトリのルートからは `make desktop`（macOS では `pnpm tauri build --bundles app` で .app だけ）と `make dev`（`pnpm tauri dev`）でも同じことができます。

ルートの `cargo build` / `cargo test` はアプリをビルドしません（workspace の `default-members` は core と command）。
文言は `desktop/src/i18n/` の辞書にあり、日本語の辞書にあるキーが英語にないと型チェックで失敗します。

## Development

```sh
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

通常テストはモデルもランタイムもダウンロードしません。
`command/tests/cli.rs` と各モジュールでFFTの往復、区間境界、リサンプルの通過域/折返し抑制、
float WAV、異常値、ハッシュ不一致、上書き防止を検証します。

`scripts/reference_engine.py` と `scripts/compare-reference.py` は**開発時だけのPython比較用**です。
元のPyTorchモデルとRust出力を比較できます。比較用PyTorchはメモリ節約のためSDPAを使います。利用時の依存関係ではありません。
この比較は44.1kHzステレオ、既定オーバーラップで行い、リサンプラの違いを除外します。

```sh
pip install torch bs-roformer==0.3.10 huggingface-hub numpy scipy soundfile
utanuki sample.wav --device cpu -o sample_stems
python scripts/compare-reference.py sample.wav sample_stems/vocals.wav
```

比較スクリプトの既定は厳密な最大絶対差0.001・SNR 40dBです。今回のfloat16重みは
最大差0.0018〜0.0021だったため、既定の厳密条件には不合格です。差を隠すために閾値は変更していません。
`scripts/compare-onnx-dsp.py` で、同じONNXグラフをPython ONNX Runtime + torch STFTで動かすと
Rust出力と最大差8e-7で一致します。差はRustのDSPではなく、ONNX配布グラフと元checkpointの差です。
`scripts/compare-fp16-weights.py` は重みを全てfp16に丸めたPyTorchとも比較します。
必要な精度に応じて `--max-abs-error` と `--min-snr-db` を明示指定できます。
検証範囲と実測値は [VALIDATION.md](VALIDATION.md) を参照してください。
GitHub ActionsはLinux/macOS/Windowsのビルド・テストとバイナリアーティファクトを用意します。
アーティファクトにはモデル・ランタイムを同梱しません。

## License and credits

Application: MIT. Weights are separately downloaded, not committed to this repository.

- Kimberley Jensen: Kim Vocal 2 (MIT at pinned source revision)
- lucidrains/BS-RoFormer: model architecture
- audiojs/mel-roformer: GPU-oriented ONNX export and float16 weights (MIT)
- unwa (pcunwa): BS-RoFormer Leap Xe weights (no license stated; not redistributed, converted locally)
- ONNX Runtime, RustFFT, Symphonia and other crates retain their own licenses.
