// Past runs for the sidebar. Display only: the app may not read an old run's files after a restart.

export type Run = { name: string; state: "done" | "failed"; seconds?: number; output?: string };

const KEY = "utanuki.history";
const MAX = 20;

export function loadHistory(): Run[] {
  try {
    const runs = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(runs) ? runs.slice(0, MAX) : [];
  } catch {
    return [];
  }
}

export function addRun(runs: Run[], run: Run): Run[] {
  const next = [run, ...runs].slice(0, MAX);
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Not remembered across restarts.
  }
  return next;
}
