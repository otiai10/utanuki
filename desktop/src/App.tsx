// The window follows the agreed mock (desktop/design/mock.html): history and a settings link on
// the left, the steps 1 choose → 2 separating → 3 done on the right, a tanuki in the corner.
import { useEffect, useRef, useState } from "react";
import { getVersion } from "@tauri-apps/api/app";
import { convertFileSrc } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import * as engine from "./engine";
import type { EngineEvent, PastRun, Separated, Status, Track } from "./engine";
import { useI18n, type Lang } from "./i18n";
import { Mascot, type Mood } from "./Mascot";
import { DEFAULTS, invalid, load, save, type Settings } from "./settings";

const AUDIO = ["wav", "flac", "mp3", "m4a", "aac", "ogg"];
const windows = navigator.userAgent.includes("Windows");
const MODEL_NAMES = ["Kim Vocal 2", "BS-RoFormer Leap Xe"];

/** `42s`, `3m05s`, `1h02m03s`, like the command line. */
function duration(ms: number) {
  const s = Math.max(0, Math.round(ms / 1000));
  const pad = (n: number) => String(n).padStart(2, "0");
  if (s >= 3600) return `${Math.floor(s / 3600)}h${pad(Math.floor(s / 60) % 60)}m${pad(s % 60)}s`;
  if (s >= 60) return `${Math.floor(s / 60)}m${pad(s % 60)}s`;
  return `${s}s`;
}

/** `5:23` for a song's length. */
function clock(seconds: number) {
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function size(bytes: number) {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  return `${Math.round(bytes / 1024 ** 2)} MB`;
}

const basename = (path: string) => path.split(/[\\/]/).pop() ?? path;

/** `12/04 15:30` from a run folder named `20261204_153012_…`. */
function stampOf(output: string) {
  const m = basename(output).match(/^\d{4}(\d{2})(\d{2})_(\d{2})(\d{2})/);
  return m ? `${m[1]}/${m[2]} ${m[3]}:${m[4]}` : "";
}

const OUTPUT_KEY = "utanuki.outputDir";
function loadOutputDir(): string | null {
  try {
    return localStorage.getItem(OUTPUT_KEY);
  } catch {
    return null;
  }
}
const localOutputDirSet = () => loadOutputDir() !== null;
function saveOutputDir(dir: string | null) {
  try {
    if (dir === null) localStorage.removeItem(OUTPUT_KEY);
    else localStorage.setItem(OUTPUT_KEY, dir);
  } catch {
    // Not remembered across restarts.
  }
}

/** One model's progress in a run. */
type ModelProgress = { label: string; chunks: number; steps: number; done: number; chunksDone: number; startedAt: number; finished: boolean };

/** What a running separation has reported so far. */
type Progress = { startedAt: number; busy: string | null; models: ModelProgress[]; log: string[] };

type Downloads = { items: Record<string, { done: number; total: number | null }>; verifying: string | null };

type Song = { path: string; track: Track | null; error?: string };

type Job =
  | { kind: "idle" }
  | { kind: "setup"; downloads: Downloads }
  | { kind: "running"; progress: Progress }
  | { kind: "done"; result: Separated }
  | { kind: "error"; message: string; log: string[] };

function reduceProgress(p: Progress, e: EngineEvent): Progress {
  const models = [...p.models];
  const last = models.length - 1;
  switch (e.kind) {
    case "log":
      return { ...p, log: [...p.log, e.message] };
    case "busy":
      return { ...p, busy: e.message, log: [...p.log, e.message] };
    case "idle":
      return { ...p, busy: null };
    case "start":
      models.push({ label: e.label, chunks: e.chunks, steps: e.stepsPerChunk, done: 0, chunksDone: 0, startedAt: Date.now(), finished: false });
      return { ...p, models };
    case "step":
      if (last >= 0) models[last] = { ...models[last], done: e.done };
      return { ...p, models };
    case "chunkDone":
      if (last >= 0) models[last] = { ...models[last], chunksDone: models[last].chunksDone + 1 };
      return { ...p, models };
    case "finish":
      if (last >= 0) models[last] = { ...models[last], finished: true };
      return { ...p, models };
    default:
      return p;
  }
}

function reduceDownloads(d: Downloads, e: EngineEvent): Downloads {
  switch (e.kind) {
    case "download":
      return { ...d, items: { ...d.items, [e.label]: { done: e.done, total: e.total } } };
    case "busy":
      return { ...d, verifying: e.message };
    case "idle":
      return { ...d, verifying: null };
    default:
      return d;
  }
}

export default function App() {
  const { t, lang } = useI18n();
  const [status, setStatus] = useState<Status | null>(null);
  const [fatal, setFatal] = useState<string | null>(null);
  const [view, setView] = useState<"steps" | "settings" | "setup">("steps");
  const [settings, setSettings] = useState<Settings>(load);
  const [song, setSong] = useState<Song | null>(null);
  const [job, setJob] = useState<Job>({ kind: "idle" });
  const [outputDir, setOutputDir] = useState<string | null>(loadOutputDir);
  const [runs, setRuns] = useState<PastRun[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [needsRestart, setNeedsRestart] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [, tick] = useState(0);
  const [version, setVersion] = useState<string | null>(null);

  const refresh = () =>
    engine
      .status(lang)
      .then(setStatus)
      .catch((e) => setFatal(String(e)));
  useEffect(() => {
    refresh();
    // Shown at the bottom of the sidebar and in About; nothing is shown if it can't be read.
    getVersion().then(setVersion, () => {});
  }, []);
  useEffect(() => save(settings), [settings]);
  // Without a saved choice, runs go to the default folder (utanuki in the Music folder).
  useEffect(() => {
    if (outputDir === null) engine.defaultOutputDir().then(setOutputDir).catch((e) => setFatal(String(e)));
  }, [outputDir]);
  const refreshRuns = () => {
    if (outputDir) engine.history(outputDir).then(setRuns).catch(() => setRuns([]));
  };
  useEffect(refreshRuns, [outputDir]);
  const changeOutputDir = (dir: string | null) => {
    saveOutputDir(dir);
    setOutputDir(dir);
  };

  const running = job.kind === "running" || job.kind === "setup";
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [running]);

  const ready = status !== null && status.runtime !== null && status.kim;
  const ensemble = settings.preset === "ensemble" && status?.leapxe === true;
  const errorText = (e: unknown) => (String(e) === "busy" ? t.busy : String(e));

  const choose = (path: string) => {
    if (running) {
      setNotice(t.busy);
      return;
    }
    setNotice(null);
    setJob({ kind: "idle" });
    setView("steps");
    setSong({ path, track: null });
    engine
      .probe(path, lang)
      .then((track) => setSong((s) => (s?.path === path ? { path, track } : s)))
      .catch((e) => setSong((s) => (s?.path === path ? { path, track: null, error: String(e) } : s)));
  };

  const start = async () => {
    if (!song || !outputDir) return;
    if (running) {
      setNotice(t.busy);
      return;
    }
    if (invalid(settings).length > 0) {
      setNotice(t.invalidSettings);
      return;
    }
    setNotice(null);
    let progress: Progress = { startedAt: Date.now(), busy: null, models: [], log: [] };
    setJob({ kind: "running", progress });
    try {
      const result = await engine.separate(song.path, { ...settings, preset: ensemble ? "ensemble" : "kim" }, outputDir, lang, (e) => {
        progress = reduceProgress(progress, e);
        setJob({ kind: "running", progress });
      });
      setJob({ kind: "done", result });
      refreshRuns();
    } catch (e) {
      if (String(e) === "busy") {
        setJob({ kind: "idle" });
        setNotice(t.busy);
        return;
      }
      setJob({ kind: "error", message: errorText(e), log: progress.log });
    }
  };

  // The drop listener is registered once; let it see the latest state.
  const chooseRef = useRef(choose);
  chooseRef.current = choose;
  const acceptsDrop = useRef(false);
  acceptsDrop.current = ready && view === "steps";
  useEffect(() => {
    const unlisten = getCurrentWebview().onDragDropEvent((event) => {
      const p = event.payload;
      if (p.type === "over" || p.type === "enter") setDragging(acceptsDrop.current);
      else if (p.type === "leave") setDragging(false);
      else if (p.type === "drop") {
        setDragging(false);
        if (acceptsDrop.current && p.paths.length > 0) chooseRef.current(p.paths[0]);
      }
    });
    return () => {
      unlisten.then((f) => f());
    };
  }, []);

  const openRun = async (run: PastRun) => {
    if (running) {
      setNotice(t.busy);
      return;
    }
    try {
      const result = await engine.openRun(run.output, lang);
      setNotice(null);
      setView("steps");
      setJob({ kind: "done", result });
    } catch {
      setNotice(t.runMissing(basename(run.output)));
      refreshRuns();
    }
  };

  const pick = async () => {
    const path = await open({ multiple: false, directory: false, filters: [{ name: t.audioFiles, extensions: AUDIO }] });
    if (typeof path === "string") choose(path);
  };

  const runSetup = async (backend: string) => {
    if (running) {
      setNotice(t.busy);
      return;
    }
    setNotice(null);
    let downloads: Downloads = { items: {}, verifying: null };
    setJob({ kind: "setup", downloads });
    try {
      const done = await engine.setup(backend, lang, (e) => {
        downloads = reduceDownloads(downloads, e);
        setJob({ kind: "setup", downloads });
      });
      setJob({ kind: "idle" });
      setNeedsRestart(done.needsRestart);
      if (!done.needsRestart) setView("steps");
      await refresh();
    } catch (e) {
      if (String(e) === "busy") {
        setJob({ kind: "idle" });
        setNotice(t.busy);
        return;
      }
      setJob({ kind: "error", message: errorText(e), log: [] });
    }
  };

  const step = job.kind === "running" ? 1 : job.kind === "done" ? 2 : 0;
  const mood: Mood = running ? "busy" : job.kind === "done" ? "done" : job.kind === "error" ? "error" : "idle";
  const currentState =
    job.kind === "running" ? t.runningShort : job.kind === "done" ? t.doneShort(duration(job.result.seconds * 1000)) : job.kind === "error" ? t.failedShort : t.notRun;

  let main;
  if (fatal) {
    main = <ErrorCard message={fatal} />;
  } else if (status === null) {
    main = <p className="hint">{t.loading}</p>;
  } else if (!ready || view === "setup" || job.kind === "setup" || needsRestart) {
    main = (
      <SetupView
        status={status}
        job={job}
        needsRestart={needsRestart}
        onSetup={runSetup}
        onBack={ready && job.kind !== "setup" ? () => setView("settings") : null}
        onDismissError={() => setJob({ kind: "idle" })}
      />
    );
  } else if (view === "settings") {
    main = (
      <SettingsView
        status={status}
        settings={settings}
        onChange={setSettings}
        outputDir={outputDir}
        onOutputDir={changeOutputDir}
        busy={running}
        onSetup={() => setView("setup")}
        onClose={() => setView("steps")}
        version={version}
      />
    );
  } else {
    main = (
      <>
        <div className="steps" aria-label="steps">
          {[t.stepChoose, t.stepRunning, t.stepDone].map((label, i) => (
            <span key={i} className={i === step ? "on" : ""}>
              {label}
            </span>
          ))}
        </div>
        {job.kind === "running" ? (
          <RunningView progress={job.progress} ensemble={ensemble} />
        ) : job.kind === "done" ? (
          <DoneView result={job.result} onAgain={() => { setJob({ kind: "idle" }); setSong(null); }} />
        ) : (
          <ChooseView
            song={song}
            dragging={dragging}
            status={status}
            settings={settings}
            onChange={setSettings}
            onPick={pick}
            onStart={start}
            error={job.kind === "error" ? job : null}
            onDismissError={() => setJob({ kind: "idle" })}
          />
        )}
      </>
    );
  }

  // At the end of the settings row, or alone before setup. In the row it is not part of the
  // button's name; the settings view says the version too.
  const versionLabel = version && (
    <small className="version" aria-hidden={ready || undefined}>
      v{version}
    </small>
  );

  return (
    <div className="app">
      <aside>
        {ready && (
          <button
            type="button"
            className="new-run"
            disabled={running}
            onClick={() => {
              setNotice(null);
              setJob({ kind: "idle" });
              setSong(null);
              setView("steps");
            }}
          >
            <span aria-hidden="true">＋</span> {t.newRun}
          </button>
        )}
        <div className="history">
          <h3>{t.history}</h3>
          {song && (job.kind === "idle" || job.kind === "running") && (
            <div className="run current">
              <div className="t">{basename(song.path)}</div>
              <div className="s">{currentState}</div>
            </div>
          )}
          {runs.map((run) => (
            <button
              type="button"
              key={run.output}
              className={`run ${job.kind === "done" && job.result.output === run.output && view === "steps" ? "current" : ""}`}
              title={run.output}
              onClick={() => openRun(run)}
            >
              <div className="t">{run.name}</div>
              <div className="s">{stampOf(run.output)} · {duration(run.seconds * 1000)}</div>
            </button>
          ))}
          {!song && runs.length === 0 && <div className="run s">{t.noHistory}</div>}
        </div>
        <div className="foot">
          {ready && (
            <button
              type="button"
              className={`settings-link ${view === "settings" ? "on" : ""}`}
              onClick={() => setView(view === "settings" ? "steps" : "settings")}
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" />
              </svg>
              {t.settings}
              {versionLabel}
            </button>
          )}
          {!ready && versionLabel}
        </div>
      </aside>
      <main>
        {notice && (
          <div className="notice" role="status">
            <span>{notice}</span>
            <button type="button" className="link" onClick={() => setNotice(null)} aria-label="×">
              ×
            </button>
          </div>
        )}
        {main}
      </main>
      <Mascot mood={mood} />
    </div>
  );
}

function SetupView(props: {
  status: Status;
  job: Job;
  needsRestart: boolean;
  onSetup: (backend: string) => void;
  onBack: (() => void) | null;
  onDismissError: () => void;
}) {
  const { t } = useI18n();
  const [backend, setBackend] = useState("auto");
  const { status, job } = props;
  const backends: [string, string][] = [
    ["auto", t.backendAuto(status.autoBackend)],
    ["cpu", t.backendCpu],
    ["coreml", t.backendCoreml],
    ["cuda", t.backendCuda],
  ];
  return (
    <section className="stack">
      <div>
        <h2>{t.setupTitle}</h2>
        <p>{t.setupLead}</p>
        <p className="hint mono">{t.setupWhere(status.dataDir)}</p>
      </div>
      {props.needsRestart ? (
        <div className="actions">
          <span>{t.setupRestart}</span>
          <button type="button" className="primary" onClick={() => engine.restart()}>
            {t.restart}
          </button>
        </div>
      ) : job.kind === "setup" ? (
        <div className="stack">
          {Object.entries(job.downloads.items).map(([label, d]) => (
            <div key={label} className="model">
              <div className="row">
                <span className="label">{label}</span>
                <span className="status">
                  {size(d.done)}
                  {d.total ? ` / ${size(d.total)}` : ""}
                </span>
              </div>
              <Bar value={d.total ? d.done / d.total : null} />
            </div>
          ))}
          {job.downloads.verifying && (
            <p className="hint">
              {t.verifying} {job.downloads.verifying}
            </p>
          )}
        </div>
      ) : (
        <div className="stack">
          <label className="field">
            <span>{t.runtimeKind}</span>
            <select value={backend} onChange={(e) => setBackend(e.target.value)}>
              {backends.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          {job.kind === "error" && <ErrorCard message={job.message} onBack={props.onDismissError} />}
          <div className="actions">
            <button type="button" className="primary" onClick={() => props.onSetup(backend)}>
              {status.runtime ? t.setupAgain : t.setupStart}
            </button>
            {props.onBack && (
              <button type="button" onClick={props.onBack}>
                {t.back}
              </button>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

function ChooseView(props: {
  song: Song | null;
  dragging: boolean;
  status: Status;
  settings: Settings;
  onChange: (s: Settings) => void;
  onPick: () => void;
  onStart: () => void;
  error: { message: string; log: string[] } | null;
  onDismissError: () => void;
}) {
  const { t } = useI18n();
  const { song, settings: s, status } = props;
  const bad = invalid(s);
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => props.onChange({ ...s, [key]: value });
  const preset = s.preset === "ensemble" && status.leapxe ? "ensemble" : "kim";
  const number = (key: "overlap" | "kimWeight" | "threads", stepBy: string, label: string, help: string) => (
    <label className={`field ${bad.includes(key) ? "bad" : ""}`}>
      <span>{label}</span>
      <input
        type="number"
        step={stepBy}
        value={Number.isNaN(s[key]) ? "" : s[key]}
        onChange={(e) => set(key, e.target.value === "" ? NaN : Number(e.target.value))}
      />
      <small>{help}</small>
    </label>
  );
  return (
    <section className="stack">
      {song ? (
        <div className={`drop ${props.dragging ? "over" : ""}`}>
          <NoteIcon />
          <div className="grow">
            <div className="file">{basename(song.path)}</div>
            <div className="meta">
              {song.track
                ? `${clock(song.track.seconds)} · ${song.track.rate} Hz · ${song.track.channels}ch · ${(song.path.split(".").pop() ?? "").toUpperCase()}`
                : song.error ?? t.reading}
            </div>
          </div>
          <button type="button" onClick={props.onPick}>
            {t.otherSong}
          </button>
        </div>
      ) : (
        <div className={`drop empty ${props.dragging ? "over" : ""}`}>
          <NoteIcon />
          <div className="grow">
            <div className="file">{t.dropTitle}</div>
            <div className="meta">{t.dropLead}</div>
          </div>
          <button type="button" onClick={props.onPick}>
            {t.chooseFile}
          </button>
        </div>
      )}

      {props.error && <ErrorCard message={props.error.message} log={props.error.log} onBack={props.onDismissError} />}


      <details open={bad.length > 0 || undefined}>
        <summary>{t.advanced}</summary>
        <div className="how" role="radiogroup" aria-labelledby="how-label">
          <span id="how-label" className="how-label">{t.how}</span>
          <div className="segmented">
            <label className={status.leapxe ? "" : "disabled"} title={status.leapxe ? undefined : t.leapxeMissing}>
              <input type="radio" name="preset" checked={preset === "ensemble"} disabled={!status.leapxe} onChange={() => set("preset", "ensemble")} />
              {t.ensemble}
            </label>
            <label>
              <input type="radio" name="preset" checked={preset === "kim"} onChange={() => set("preset", "kim")} />
              {t.kimOnly}
            </label>
          </div>
          <span className="hint">{status.leapxe ? (preset === "ensemble" ? t.ensembleDesc : t.kimOnlyDesc) : t.leapxeMissing}</span>
        </div>
        <div className="adv">
          {number("overlap", "0.125", t.overlap, t.overlapHelp)}
          {number("kimWeight", "0.05", t.kimWeight, t.kimWeightHelp)}
          <label className="field">
            <span>{t.device}</span>
            <select value={s.device} onChange={(e) => set("device", e.target.value as Settings["device"])}>
              <option value="auto">{t.deviceAuto}</option>
              <option value="cpu">CPU</option>
              <option value="coreml">Core ML</option>
              <option value="cuda">CUDA</option>
              <option value="directml">DirectML</option>
            </select>
          </label>
          {number("threads", "1", t.threads, t.threadsHelp)}
          <label className="field">
            <span>{t.coremlUnits}</span>
            <select value={s.coremlUnits} onChange={(e) => set("coremlUnits", e.target.value as Settings["coremlUnits"])}>
              <option value="gpu">{t.unitsGpu}</option>
              <option value="all">{t.unitsAll}</option>
              <option value="ane">{t.unitsAne}</option>
              <option value="cpu">{t.unitsCpu}</option>
            </select>
          </label>
        </div>
      </details>

      <div className="actions">
        <button type="button" className="primary" onClick={props.onStart} disabled={!song || !!song.error || bad.length > 0}>
          {t.start}
        </button>
        <span className="hint">{bad.length > 0 ? t.invalidSettings : t.noCancel}</span>
      </div>
    </section>
  );
}

function RunningView({ progress, ensemble }: { progress: Progress; ensemble: boolean }) {
  const { t } = useI18n();
  const now = Date.now();
  const count = ensemble ? 2 : 1;
  const rows = Array.from({ length: count }, (_, i) => {
    const m = progress.models[i];
    const placeholder = `[${i + 1}/${count}] ${MODEL_NAMES[i]}`;
    if (!m) {
      const loading = i === progress.models.length && progress.busy;
      return { label: placeholder, status: loading ? t.loadingModel : t.waiting, value: null as number | null, wait: !!loading };
    }
    if (m.finished) return { label: m.label, status: `${t.modelDone} · ${duration(now - m.startedAt)}`, value: 1, wait: false };
    const status =
      m.chunksDone > 0
        ? t.chunkLeft(m.chunksDone, m.chunks, duration(((now - m.startedAt) / m.chunksDone) * (m.chunks - m.chunksDone)))
        : t.chunkEstimating(0, m.chunks);
    return { label: m.label, status, value: m.done / (m.chunks * m.steps), wait: false };
  });
  const writing = progress.models.length === count && progress.models[count - 1].finished;
  return (
    <section className="stack">
      {rows.map((r, i) => (
        <div className="model" key={i}>
          <div className="row">
            <span className="label">{r.label}</span>
            <span className="status">{r.status}</span>
          </div>
          <Bar value={r.value} wait={r.wait} />
        </div>
      ))}
      <div className="total">
        <span>{writing ? t.writing : ""}</span>
        <span>{t.elapsed(duration(now - progress.startedAt))}</span>
      </div>
      <Log lines={progress.log} />
      <p className="hint">{t.noCancel}</p>
    </section>
  );
}

function DoneView({ result, onAgain }: { result: Separated; onAgain: () => void }) {
  const { t } = useI18n();
  const preset = result.preset === "ensemble" ? t.ensemble : t.kimOnly;
  return (
    <section className="stack">
      <Stem key={result.vocals} name={t.vocals} file="vocals.wav" path={result.vocals} peaks={result.vocalsPeaks} color="--vocal" />
      <Stem key={result.instrumental} name={t.instrumental} file="instrumental.wav" path={result.instrumental} peaks={result.instrumentalPeaks} color="--inst" />
      <div className="facts">
        <Fact k={t.timeTaken} v={duration(result.seconds * 1000)} />
        <Fact k={t.presetUsed} v={preset} />
        <Fact k={t.provider} v={result.provider} />
        <Fact k={t.gpuShare} v={result.gpuShare === null ? "—" : `${(result.gpuShare * 100).toFixed(1)}%`} />
      </div>
      <div className="actions">
        <button type="button" className="primary" onClick={() => revealItemInDir(result.vocals)}>
          {windows ? t.revealWindows : t.reveal}
        </button>
        <button type="button" onClick={onAgain}>
          {t.again}
        </button>
        <span className="hint mono" title={result.output}>{t.savedTo(basename(result.output) + "/")}</span>
      </div>
    </section>
  );
}

const SEEK_STEP = 5;

function Stem(props: { name: string; file: string; path: string; peaks: number[]; color: string }) {
  const { t } = useI18n();
  const canvas = useRef<HTMLCanvasElement>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const dragging = useRef(false);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  // The length in seconds; 0 until the audio's metadata has loaded, and seeking waits for it.
  const [length, setLength] = useState(0);
  const at = length ? time / length : 0;

  useEffect(() => {
    const draw = () => {
      const c = canvas.current;
      if (!c) return;
      const dpr = devicePixelRatio || 1;
      const w = c.clientWidth;
      const h = c.clientHeight;
      c.width = w * dpr;
      c.height = h * dpr;
      const g = c.getContext("2d");
      if (!g) return;
      g.scale(dpr, dpr);
      g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(props.color).trim() || "#888";
      const loud = Math.max(...props.peaks, 1e-6);
      const bars = Math.floor(w / 2);
      for (let x = 0; x < bars; x++) {
        const p = props.peaks[Math.floor((x / bars) * props.peaks.length)] ?? 0;
        const a = Math.max(0.5, (p / loud) * (h / 2));
        // Played part solid, the rest lighter.
        g.globalAlpha = x / bars < at ? 1 : 0.4;
        g.fillRect(x * 2, h / 2 - a, 1.4, a * 2);
      }
    };
    draw();
    addEventListener("resize", draw);
    return () => removeEventListener("resize", draw);
  }, [props.peaks, props.color, at]);

  const seek = (seconds: number) => {
    const a = audio.current;
    if (!a || !length) return;
    const next = Math.min(length, Math.max(0, seconds));
    a.currentTime = next;
    setTime(next);
  };
  const seekTo = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    seek(((e.clientX - box.left) / box.width) * length);
  };
  const endDrag = () => (dragging.current = false);
  const toggle = () => {
    const a = audio.current;
    if (!a) return;
    if (a.paused) a.play();
    else a.pause();
  };
  const position = `${clock(Math.floor(time))} / ${length ? clock(length) : "-:--"}`;
  return (
    <div className="stem">
      <div className="n">
        {props.name}
        <small>{props.file}</small>
        <small className="pos">{position}</small>
      </div>
      <canvas
        ref={canvas}
        role="slider"
        tabIndex={length ? 0 : -1}
        aria-label={t.seekLabel(props.name)}
        aria-disabled={!length}
        aria-valuemin={0}
        aria-valuemax={Math.round(length)}
        aria-valuenow={Math.floor(time)}
        aria-valuetext={position}
        onPointerDown={(e) => {
          if (!length) return;
          dragging.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          seekTo(e);
        }}
        onPointerMove={(e) => dragging.current && seekTo(e)}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onKeyDown={(e) => {
          const to = { ArrowLeft: time - SEEK_STEP, ArrowRight: time + SEEK_STEP, Home: 0, End: length }[e.key];
          if (to === undefined) return;
          e.preventDefault();
          seek(to);
        }}
      />
      <button type="button" onClick={toggle}>
        {playing ? t.pause : t.play}
      </button>
      <audio
        ref={audio}
        preload="metadata"
        src={convertFileSrc(props.path)}
        onLoadedMetadata={(e) => Number.isFinite(e.currentTarget.duration) && setLength(e.currentTarget.duration)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onTimeUpdate={(e) => !dragging.current && setTime(e.currentTarget.currentTime)}
      />
    </div>
  );
}

const Fact = ({ k, v }: { k: string; v: string }) => (
  <div className="fact">
    <div className="k">{k}</div>
    <div className="v">{v}</div>
  </div>
);

const BIB = `@article{wang2023melroformer,
  title={Mel-Band RoFormer for Music Source Separation},
  author={Wang, Ju-Chiang and Lu, Wei-Tsung and Won, Minz},
  journal={arXiv preprint arXiv:2310.01809},
  year={2023}
}
@article{lu2023bsroformer,
  title={Music Source Separation with Band-Split RoPE Transformer},
  author={Lu, Wei-Tsung and Wang, Ju-Chiang and Kong, Qiuqiang and Hung, Yun-Ning},
  journal={arXiv preprint arXiv:2309.02612},
  year={2023}
}`;

function SettingsView(props: {
  status: Status;
  settings: Settings;
  onChange: (s: Settings) => void;
  outputDir: string | null;
  onOutputDir: (dir: string | null) => void;
  busy: boolean;
  onSetup: () => void;
  onClose: () => void;
  version: string | null;
}) {
  const { t, lang, setLang } = useI18n();
  const chooseDir = async () => {
    const dir = await open({ directory: true, multiple: false, defaultPath: props.outputDir ?? undefined });
    if (typeof dir === "string") props.onOutputDir(dir);
  };
  const { status, settings: s } = props;
  const [copy, setCopy] = useState("");
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => props.onChange({ ...s, [key]: value });
  return (
    <section className="stack settings">
      <div className="set-head">
        <h2>{t.settings}</h2>
        <button type="button" onClick={props.onClose}>
          {t.back}
        </button>
      </div>

      <div className="set-group">
        <h4>{t.models}</h4>
        <Row k="Kim Vocal 2" v={<><span className="mono">{status.kimPath}</span> <span className="ok">{t.have}</span></>} />
        <Row
          k="BS-RoFormer Leap Xe"
          v={<><span className="mono">{status.leapxePath}</span> {status.leapxe ? <span className="ok">{t.have}</span> : <span className="warn">{t.missing}</span>}</>}
        />
        <p className="hint">{t.leapxeNote}</p>
      </div>

      <div className="set-group">
        <h4>{t.environment}</h4>
        <Row
          k="ONNX Runtime"
          v={status.runtime ? `${status.runtimeVersion ?? "?"}（${status.runtime}）` : t.runtimeNone}
          action={
            <button type="button" onClick={props.onSetup} disabled={props.busy}>
              {t.change}
            </button>
          }
        />
        <Row
          k={t.device}
          v={
            <select value={s.device} onChange={(e) => set("device", e.target.value as Settings["device"])}>
              <option value="auto">{t.deviceAuto}</option>
              <option value="cpu">CPU</option>
              <option value="coreml">Core ML</option>
              <option value="cuda">CUDA</option>
              <option value="directml">DirectML</option>
            </select>
          }
        />
        <Row k={t.coremlCache} v={size(status.coremlCacheBytes)} />
      </div>

      <div className="set-group">
        <h4>{t.defaults}</h4>
        <Row
          k={t.how}
          v={
            <select value={s.preset} onChange={(e) => set("preset", e.target.value as Settings["preset"])}>
              <option value="ensemble">{t.ensemble}</option>
              <option value="kim">{t.kimOnly}</option>
            </select>
          }
        />
        <Row
          k={t.saveLocation}
          v={<span className="mono">{props.outputDir ?? "…"}</span>}
          action={
            <span className="actions">
              <button type="button" onClick={chooseDir} disabled={props.busy}>
                {t.change}
              </button>
              {localOutputDirSet() && (
                <button type="button" onClick={() => props.onOutputDir(null)} disabled={props.busy}>
                  {t.useDefault}
                </button>
              )}
            </span>
          }
        />
        <Row
          k={t.language}
          v={
            <select aria-label={t.language} value={lang} onChange={(e) => setLang(e.target.value as Lang)}>
              <option value="ja">日本語</option>
              <option value="en">English</option>
            </select>
          }
        />
        <div className="actions">
          <button type="button" onClick={() => props.onChange(DEFAULTS)}>
            ↺ {t.defaults}
          </button>
        </div>
      </div>

      <div className="set-group">
        <h4>{t.about}</h4>
        <Row k="utanuki" v={props.version ? `${props.version} · MIT License` : "MIT License"} />
        <Row k="Kim Vocal 2" v={<>{t.weightsBy}: Kimberley Jensen（MIT）<br />{t.onnxBy}: audiojs/mel-roformer（MIT）</>} />
        <Row k="BS-RoFormer Leap Xe" v={<>{t.weightsBy}: unwa (pcunwa)<br /><span className="warn">{t.leapxeLicense}</span></>} />
        <Row k={t.architecture} v="lucidrains/BS-RoFormer" />
        <Row k="ONNX Runtime" v="Microsoft · MIT License" />
        <Row k={t.otherLibraries} v={t.otherLibrariesValue} />
      </div>

      <div className="set-group">
        <h4>{t.citation}</h4>
        <p className="hint">{t.citationLead}</p>
        <div className="mono small cite">
          <div>Ju-Chiang Wang, Wei-Tsung Lu, Minz Won. “Mel-Band RoFormer for Music Source Separation.” arXiv:2310.01809, 2023.</div>
          <div>Wei-Tsung Lu, Ju-Chiang Wang, Qiuqiang Kong, Yun-Ning Hung. “Music Source Separation with Band-Split RoPE Transformer.” arXiv:2309.02612, 2023.</div>
        </div>
        <div className="actions">
          <button
            type="button"
            onClick={() => navigator.clipboard.writeText(BIB).then(() => setCopy(t.copied), () => setCopy(t.copyFailed))}
          >
            {t.copyBib}
          </button>
          <span className="hint">{copy}</span>
        </div>
      </div>
    </section>
  );
}

const Row = ({ k, v, action }: { k: string; v: React.ReactNode; action?: React.ReactNode }) => (
  <div className="set-row">
    <span className="k">{k}</span>
    <span className="v">{v}</span>
    <span>{action}</span>
  </div>
);

function ErrorCard(props: { message: string; log?: string[]; onBack?: () => void }) {
  const { t } = useI18n();
  return (
    <div className="error" role="alert">
      <strong>{t.failed}</strong>
      <pre>{props.message}</pre>
      {props.log && <Log lines={props.log} />}
      {props.onBack && (
        <button type="button" onClick={props.onBack}>
          {t.back}
        </button>
      )}
    </div>
  );
}

function Bar({ value, wait }: { value: number | null; wait?: boolean }) {
  const indeterminate = wait || value === null;
  return (
    <div
      className={`bar ${indeterminate ? "wait" : ""}`}
      role="progressbar"
      aria-valuenow={indeterminate ? undefined : Math.round((value ?? 0) * 100)}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <i style={indeterminate ? undefined : { width: `${Math.min(100, (value ?? 0) * 100)}%` }} />
    </div>
  );
}

function Log({ lines }: { lines: string[] }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [lines.length]);
  if (lines.length === 0) return null;
  return (
    <div className="log" ref={box} aria-live="polite">
      {lines.join("\n")}
    </div>
  );
}

const NoteIcon = () => (
  <div className="icon" aria-hidden="true">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M9 18V5l12-2v13" />
      <circle cx="6" cy="18" r="3" />
      <circle cx="18" cy="16" r="3" />
    </svg>
  </div>
);
