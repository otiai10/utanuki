import { useEffect, useRef, useState } from "react";
import { convertFileSrc } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import * as engine from "./engine";
import type { EngineEvent, Separated, Status } from "./engine";
import { useI18n, type Lang } from "./i18n";
import { DEFAULTS, invalid, load, save, type Settings } from "./settings";

const AUDIO = ["wav", "flac", "mp3", "m4a", "aac", "ogg"];
const windows = navigator.userAgent.includes("Windows");

/** `42s`, `3m05s`, `1h02m03s`, like the command line. */
function duration(ms: number) {
  const s = Math.max(0, Math.round(ms / 1000));
  const pad = (n: number) => String(n).padStart(2, "0");
  if (s >= 3600) return `${Math.floor(s / 3600)}h${pad(Math.floor(s / 60) % 60)}m${pad(s % 60)}s`;
  if (s >= 60) return `${Math.floor(s / 60)}m${pad(s % 60)}s`;
  return `${s}s`;
}

function mib(bytes: number) {
  return `${(bytes / 1024 / 1024).toFixed(0)} MB`;
}

/** What a running separation has reported so far. */
type Progress = {
  startedAt: number;
  busy: string | null;
  model: { label: string; chunks: number; steps: number; done: number; chunksDone: number; startedAt: number } | null;
  log: string[];
};

type Downloads = { items: Record<string, { done: number; total: number | null }>; verifying: string | null };

type Job =
  | { kind: "idle" }
  | { kind: "setup"; downloads: Downloads }
  | { kind: "running"; input: string; progress: Progress }
  | { kind: "done"; result: Separated; log: string[] }
  | { kind: "error"; message: string; log: string[] };

function reduceProgress(p: Progress, e: EngineEvent): Progress {
  switch (e.kind) {
    case "log":
      return { ...p, log: [...p.log, e.message] };
    case "busy":
      return { ...p, busy: e.message };
    case "idle":
      return { ...p, busy: null };
    case "start":
      return {
        ...p,
        model: { label: e.label, chunks: e.chunks, steps: e.stepsPerChunk, done: 0, chunksDone: 0, startedAt: Date.now() },
      };
    case "step":
      return p.model ? { ...p, model: { ...p.model, done: e.done } } : p;
    case "chunkDone":
      return p.model ? { ...p, model: { ...p.model, chunksDone: p.model.chunksDone + 1 } } : p;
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
  const { t, lang, setLang } = useI18n();
  const [status, setStatus] = useState<Status | null>(null);
  const [fatal, setFatal] = useState<string | null>(null);
  const [showSetup, setShowSetup] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [settings, setSettings] = useState<Settings>(load);
  const [job, setJob] = useState<Job>({ kind: "idle" });
  const [notice, setNotice] = useState<string | null>(null);
  const [needsRestart, setNeedsRestart] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [, tick] = useState(0);

  const refresh = () =>
    engine
      .status()
      .then(setStatus)
      .catch((e) => setFatal(String(e)));
  useEffect(() => {
    refresh();
  }, []);
  useEffect(() => save(settings), [settings]);

  const running = job.kind === "running" || job.kind === "setup";
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [running]);

  const ready = status !== null && status.runtime !== null && status.kim;
  const errorText = (e: unknown) => (String(e) === "busy" ? t.busy : String(e));

  const start = async (input: string) => {
    if (running) {
      setNotice(t.busy);
      return;
    }
    if (invalid(settings).length > 0) {
      setNotice(t.invalidSettings);
      setShowSettings(true);
      return;
    }
    setNotice(null);
    let progress: Progress = { startedAt: Date.now(), busy: null, model: null, log: [] };
    setJob({ kind: "running", input, progress });
    try {
      const result = await engine.separate(input, settings, (e) => {
        progress = reduceProgress(progress, e);
        setJob({ kind: "running", input, progress });
      });
      setJob({ kind: "done", result, log: progress.log });
    } catch (e) {
      if (String(e) === "busy") {
        setNotice(t.busy);
        return;
      }
      setJob({ kind: "error", message: errorText(e), log: progress.log });
    }
  };

  // Keep the latest `start` for the drop listener, which is registered once.
  const startRef = useRef(start);
  startRef.current = start;
  const acceptsDrop = useRef(false);
  acceptsDrop.current = ready && !showSetup;
  useEffect(() => {
    const unlisten = getCurrentWebview().onDragDropEvent((event) => {
      const p = event.payload;
      if (p.type === "over" || p.type === "enter") setDragging(acceptsDrop.current);
      else if (p.type === "leave") setDragging(false);
      else if (p.type === "drop") {
        setDragging(false);
        if (acceptsDrop.current && p.paths.length > 0) startRef.current(p.paths[0]);
      }
    });
    return () => {
      unlisten.then((f) => f());
    };
  }, []);

  const choose = async () => {
    const path = await open({ multiple: false, directory: false, filters: [{ name: t.audioFiles, extensions: AUDIO }] });
    if (typeof path === "string") start(path);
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
      const done = await engine.setup(backend, (e) => {
        downloads = reduceDownloads(downloads, e);
        setJob({ kind: "setup", downloads });
      });
      setJob({ kind: "idle" });
      setNeedsRestart(done.needsRestart);
      if (!done.needsRestart) setShowSetup(false);
      await refresh();
    } catch (e) {
      if (String(e) === "busy") {
        setNotice(t.busy);
        return;
      }
      setJob({ kind: "error", message: errorText(e), log: [] });
    }
  };

  const header = (
    <header className="top">
      <div className="mark">
        <img src="/mascot/front.png" alt="" width={36} height={34} />
        utanuki
      </div>
      <div className="tools">
        <select aria-label={t.language} value={lang} onChange={(e) => setLang(e.target.value as Lang)}>
          <option value="ja">日本語</option>
          <option value="en">English</option>
        </select>
        {ready && (
          <button className="ghost" onClick={() => setShowSettings(true)}>
            {t.settings}
          </button>
        )}
      </div>
    </header>
  );

  let body;
  if (fatal) {
    body = <ErrorView title={t.failed} message={fatal} />;
  } else if (status === null) {
    body = <p className="muted center">{t.loading}</p>;
  } else if (!ready || showSetup || job.kind === "setup" || needsRestart) {
    body = (
      <SetupView
        status={status}
        job={job}
        needsRestart={needsRestart}
        onSetup={runSetup}
        onBack={ready && job.kind !== "setup" ? () => setShowSetup(false) : null}
        onDismissError={() => setJob({ kind: "idle" })}
      />
    );
  } else if (job.kind === "running") {
    body = <RunningView input={job.input} progress={job.progress} />;
  } else if (job.kind === "done") {
    body = <DoneView result={job.result} onAgain={() => setJob({ kind: "idle" })} />;
  } else if (job.kind === "error") {
    body = <ErrorView title={t.failed} message={job.message} log={job.log} onBack={() => setJob({ kind: "idle" })} />;
  } else {
    body = (
      <div className={`drop ${dragging ? "over" : ""}`}>
        <img src={dragging ? "/mascot/happy.png" : "/mascot/listen.png"} alt="" className="sprite" />
        <h1>{t.dropTitle}</h1>
        <p className="muted">{t.dropLead}</p>
        {!status.leapxe && settings.preset === "auto" && <p className="hint">{t.leapxeMissing}</p>}
        <p className="muted small">{t.dropOr}</p>
        <button onClick={choose}>{t.chooseFile}</button>
      </div>
    );
  }

  return (
    <main>
      {header}
      {notice && (
        <div className="notice" role="status">
          {notice}
          <button className="ghost small" onClick={() => setNotice(null)} aria-label={t.close}>
            ×
          </button>
        </div>
      )}
      <section className="body">{body}</section>
      {showSettings && (
        <SettingsPanel
          settings={settings}
          onChange={setSettings}
          busy={running}
          onClose={() => setShowSettings(false)}
          onSetup={() => {
            setShowSettings(false);
            setShowSetup(true);
          }}
        />
      )}
    </main>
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
    <div className="setup">
      <img src="/mascot/sleep.png" alt="" className="sprite" />
      <h1>{t.setupTitle}</h1>
      <p>{t.setupLead}</p>
      <p className="muted small">{t.setupWhere(status.dataDir)}</p>
      {props.needsRestart ? (
        <div className="panel">
          <p>{t.setupRestart}</p>
          <button onClick={() => engine.restart()}>{t.restart}</button>
        </div>
      ) : job.kind === "setup" ? (
        <div className="panel">
          {Object.entries(job.downloads.items).map(([label, d]) => (
            <div key={label} className="download">
              <div className="row">
                <span>{label}</span>
                <span className="mono">
                  {mib(d.done)}
                  {d.total ? ` / ${mib(d.total)}` : ""}
                </span>
              </div>
              <Bar value={d.total ? d.done / d.total : null} />
            </div>
          ))}
          {job.downloads.verifying && (
            <p className="muted">
              {t.verifying} <span className="small">{job.downloads.verifying}</span>
            </p>
          )}
        </div>
      ) : (
        <div className="panel">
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
          {job.kind === "error" && (
            <ErrorView title={t.failed} message={job.message} onBack={props.onDismissError} />
          )}
          <div className="actions">
            <button onClick={() => props.onSetup(backend)}>{status.runtime ? t.setupAgain : t.setupStart}</button>
            {props.onBack && (
              <button className="ghost" onClick={props.onBack}>
                {t.back}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function RunningView({ input, progress }: { input: string; progress: Progress }) {
  const { t } = useI18n();
  const m = progress.model;
  const now = Date.now();
  let stage = t.preparing;
  let value: number | null = null;
  let eta = t.estimating;
  if (m && !progress.busy) {
    stage = t.separating(m.label);
    value = m.done / (m.chunks * m.steps);
    if (m.chunksDone > 0) {
      const perChunk = (now - m.startedAt) / m.chunksDone;
      eta = t.left(duration(perChunk * (m.chunks - m.chunksDone)));
    }
  }
  return (
    <div className="running">
      <img src="/mascot/sing.png" alt="" className="sprite" />
      <p className="muted small file">{input}</p>
      <h1>{stage}</h1>
      {progress.busy && <p className="muted small">{progress.busy}</p>}
      <Bar value={value} />
      <div className="row muted small">
        <span>{m && !progress.busy ? `${t.chunk(m.chunksDone, m.chunks)} · ${eta}` : ""}</span>
        <span>{t.elapsed(duration(now - progress.startedAt))}</span>
      </div>
      <p className="muted small">{t.noCancel}</p>
      <Log lines={progress.log} />
    </div>
  );
}

function DoneView({ result, onAgain }: { result: Separated; onAgain: () => void }) {
  const { t } = useI18n();
  return (
    <div className="done">
      <img src="/mascot/celebrate.png" alt="" className="sprite" />
      <h1>{t.doneTitle}</h1>
      <p className="muted small file">{result.output}</p>
      {(
        [
          [t.vocals, result.vocals],
          [t.instrumental, result.instrumental],
        ] as const
      ).map(([label, path]) => (
        <div key={path} className="stem">
          <span>{label}</span>
          <audio controls preload="metadata" src={convertFileSrc(path)} />
        </div>
      ))}
      <div className="actions">
        <button onClick={() => revealItemInDir(result.vocals)}>{windows ? t.revealWindows : t.reveal}</button>
        <button className="ghost" onClick={onAgain}>
          {t.another}
        </button>
      </div>
    </div>
  );
}

function ErrorView(props: { title: string; message: string; log?: string[]; onBack?: () => void }) {
  const { t } = useI18n();
  return (
    <div className="error" role="alert">
      <img src="/mascot/surprised.png" alt="" className="sprite small" />
      <h2>{props.title}</h2>
      <pre>{props.message}</pre>
      {props.log && <Log lines={props.log} />}
      {props.onBack && (
        <button className="ghost" onClick={props.onBack}>
          {t.tryAgain}
        </button>
      )}
    </div>
  );
}

function Bar({ value }: { value: number | null }) {
  return (
    <div className={`bar ${value === null ? "indeterminate" : ""}`} role="progressbar"
      aria-valuenow={value === null ? undefined : Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div style={value === null ? undefined : { width: `${Math.min(100, value * 100)}%` }} />
    </div>
  );
}

function Log({ lines }: { lines: string[] }) {
  if (lines.length === 0) return null;
  return (
    <details className="log">
      <summary>log</summary>
      <pre>{lines.join("\n")}</pre>
    </details>
  );
}

function SettingsPanel(props: {
  settings: Settings;
  onChange: (s: Settings) => void;
  /** A job is running: the runtime must not be replaced now. */
  busy: boolean;
  onClose: () => void;
  onSetup: () => void;
}) {
  const { t } = useI18n();
  const s = props.settings;
  const bad = invalid(s);
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => props.onChange({ ...s, [key]: value });
  const number = (key: "overlap" | "kimWeight" | "threads", step: string, help: string, label: string) => (
    <label className={`field ${bad.includes(key) ? "bad" : ""}`}>
      <span>{label}</span>
      <input
        type="number"
        step={step}
        value={Number.isNaN(s[key]) ? "" : s[key]}
        onChange={(e) => set(key, e.target.value === "" ? NaN : Number(e.target.value))}
      />
      <small>{help}</small>
    </label>
  );
  return (
    <div className="sheet" role="dialog" aria-label={t.settings}>
      <div className="sheet-body">
        <div className="row">
          <h2>{t.settings}</h2>
          <button className="ghost" onClick={props.onClose}>
            {t.close}
          </button>
        </div>
        <label className="field">
          <span>{t.preset}</span>
          <select value={s.preset} onChange={(e) => set("preset", e.target.value as Settings["preset"])}>
            <option value="auto">{t.presetAuto}</option>
            <option value="kim">{t.presetKim}</option>
            <option value="leapxe">{t.presetLeapxe}</option>
            <option value="ensemble">{t.presetEnsemble}</option>
          </select>
        </label>
        {number("overlap", "0.125", t.overlapHelp, t.overlap)}
        {number("kimWeight", "0.05", t.kimWeightHelp, t.kimWeight)}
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
        <label className="field">
          <span>{t.coremlUnits}</span>
          <select value={s.coremlUnits} onChange={(e) => set("coremlUnits", e.target.value as Settings["coremlUnits"])}>
            <option value="gpu">{t.unitsGpu}</option>
            <option value="all">{t.unitsAll}</option>
            <option value="ane">{t.unitsAne}</option>
            <option value="cpu">{t.unitsCpu}</option>
          </select>
        </label>
        {number("threads", "1", t.threadsHelp, t.threads)}
        <div className="actions">
          <button className="ghost" onClick={() => props.onChange(DEFAULTS)}>
            {t.reset}
          </button>
          <button className="ghost" onClick={props.onSetup} disabled={props.busy}>
            {t.setupAgain}
          </button>
        </div>
      </div>
    </div>
  );
}
