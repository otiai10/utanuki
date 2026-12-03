// The six options the window exposes. Defaults and ranges match the command line
// (command/src/main.rs) and the engine's checks (core/src/pipeline.rs).

export type Settings = {
  preset: "auto" | "kim" | "leapxe" | "ensemble";
  overlap: number;
  device: "auto" | "cpu" | "cuda" | "coreml" | "directml";
  kimWeight: number;
  threads: number;
  coremlUnits: "gpu" | "all" | "ane" | "cpu";
};

export const DEFAULTS: Settings = {
  preset: "auto",
  overlap: 0.75,
  device: "auto",
  kimWeight: 0.15,
  threads: 4,
  coremlUnits: "gpu",
};

/** The settings that are out of range. */
export function invalid(s: Settings): (keyof Settings)[] {
  const bad: (keyof Settings)[] = [];
  if (!(Number.isFinite(s.overlap) && s.overlap >= 0 && s.overlap <= 0.875)) bad.push("overlap");
  if (!(Number.isFinite(s.kimWeight) && s.kimWeight >= 0 && s.kimWeight <= 1)) bad.push("kimWeight");
  if (!(Number.isInteger(s.threads) && s.threads > 0)) bad.push("threads");
  return bad;
}

const KEY = "utanuki.settings";

export function load(): Settings {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    return { ...DEFAULTS, ...saved };
  } catch {
    return DEFAULTS;
  }
}

export function save(s: Settings) {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // Not remembered across restarts.
  }
}
