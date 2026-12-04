// The Rust side (src-tauri/src/main.rs): commands and the events they stream.
import { Channel, invoke } from "@tauri-apps/api/core";
import type { Lang } from "./i18n";
import type { Settings } from "./settings";

export type EngineEvent =
  | { kind: "log"; message: string }
  | { kind: "busy"; message: string }
  | { kind: "idle" }
  | { kind: "start"; label: string; chunks: number; stepsPerChunk: number }
  | { kind: "step"; done: number }
  | { kind: "chunkDone" }
  | { kind: "finish" }
  | { kind: "download"; label: string; done: number; total: number | null };

export type Status = {
  dataDir: string;
  runtime: string | null;
  runtimeVersion: string | null;
  kim: boolean;
  kimPath: string;
  leapxe: boolean;
  leapxePath: string;
  coremlCacheBytes: number;
  autoBackend: string;
};

export type Track = { seconds: number; rate: number; channels: number };

export type Separated = {
  output: string;
  vocals: string;
  instrumental: string;
  seconds: number;
  preset: string;
  provider: string;
  gpuShare: number | null;
  vocalsPeaks: number[];
  instrumentalPeaks: number[];
};

function channel(onEvent: (e: EngineEvent) => void) {
  const ch = new Channel<EngineEvent>();
  ch.onmessage = onEvent;
  return ch;
}

// Commands that can fail with an engine message take the window's language: the engine writes
// its errors and status lines in it.

export const status = (lang: Lang) => invoke<Status>("status", { lang });

export const setup = (backend: string, lang: Lang, onEvent: (e: EngineEvent) => void) =>
  invoke<{ needsRestart: boolean }>("setup", { backend, lang, onEvent: channel(onEvent) });

export const separate = (input: string, settings: Settings, outputDir: string, lang: Lang, onEvent: (e: EngineEvent) => void) =>
  invoke<Separated>("separate", { input, settings, outputDir, lang, onEvent: channel(onEvent) });

/** A finished run in the output folder. */
export type PastRun = { output: string; name: string; seconds: number };

export const defaultOutputDir = () => invoke<string>("default_output_dir");
export const history = (dir: string) => invoke<PastRun[]>("history", { dir });
export const openRun = (output: string, lang: Lang) => invoke<Separated>("open_run", { output, lang });

export const probe = (input: string, lang: Lang) => invoke<Track>("probe", { input, lang });

export const restart = () => invoke("restart");
