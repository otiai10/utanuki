// The options the window exposes (the choose step and its advanced section). Defaults and ranges
// match the command line (command/src/main.rs) and the engine's checks (core/src/pipeline.rs).

export type Settings = {
  /** The ensemble needs the Leap Xe graphs; without them the app separates with Kim alone. */
  preset: "ensemble" | "kim";
  overlap: number;
  device: "auto" | "cpu" | "cuda" | "coreml" | "directml";
  kimWeight: number;
  threads: number;
  coremlUnits: "gpu" | "all" | "ane" | "cpu";
};

export const DEFAULTS: Settings = {
  preset: "ensemble",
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
    const saved = { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") };
    if (saved.preset !== "ensemble" && saved.preset !== "kim") saved.preset = DEFAULTS.preset;
    return saved;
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
