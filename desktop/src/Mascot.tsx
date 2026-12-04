import { useEffect, useRef, useState } from "react";

/** What the app is doing, as the tanuki shows it. */
export type Mood = "idle" | "busy" | "done" | "error";

// The art: "side" faces left; "turn", "diagonal-up" and "diagonal-down" face right (as on the site).
const FOLLOW = ["front", "turn", "side", "up", "down", "diagonal-up", "diagonal-down"];
const BUSY = ["sing", "note", "listen", "happy"];
const ALL = [...FOLLOW, ...BUSY, "celebrate", "surprised", "sleep"];

/** Where the tanuki looks for a pointer at (x, y), seen from the box `r`. */
function look(r: DOMRect, x: number, y: number): [string, boolean] {
  const dx = x - (r.left + r.width / 2);
  const dy = y - (r.top + r.height * 0.38); // from the face
  const left = dx < 0;
  const nx = Math.abs(dx) / Math.max(innerWidth / 2, 1);
  const elev = (Math.atan2(-dy, Math.abs(dx)) * 180) / Math.PI;
  if (Math.hypot(dx, dy) < r.width * 0.2) return ["front", false];
  if (elev > 60) return ["up", false];
  if (elev < -60) return ["down", false];
  if (elev > 25) return ["diagonal-up", left];
  if (elev < -25) return ["diagonal-down", left];
  if (nx < 0.12) return ["front", false];
  if (nx < 0.45) return ["turn", left];
  return ["side", !left];
}

/**
 * A small tanuki in the bottom-right corner. It turns toward the pointer, keeps busy while the
 * engine works, cheers when a run finishes and is startled by an error. It never takes clicks.
 */
export function Mascot({ mood }: { mood: Mood }) {
  const box = useRef<HTMLDivElement>(null);
  const [pose, setPose] = useState<[string, boolean]>(["front", false]);
  const [frame, setFrame] = useState(0);
  const [cheering, setCheering] = useState(false);
  const [asleep, setAsleep] = useState(false);
  const pointer = useRef<[number, number] | null>(null);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  useEffect(() => {
    ALL.forEach((n) => {
      new Image().src = `/mascot/${n}.png`;
    });
  }, []);

  useEffect(() => {
    let idle: ReturnType<typeof setTimeout>;
    const wake = () => {
      clearTimeout(idle);
      setAsleep(false);
      idle = setTimeout(() => setAsleep(true), 30000);
    };
    const move = (e: PointerEvent) => {
      pointer.current = [e.clientX, e.clientY];
      wake();
      if (box.current) setPose(look(box.current.getBoundingClientRect(), e.clientX, e.clientY));
    };
    addEventListener("pointermove", move, { passive: true });
    wake();
    return () => {
      removeEventListener("pointermove", move);
      clearTimeout(idle);
    };
  }, []);

  // Busy: flip through the singing poses.
  useEffect(() => {
    if (mood !== "busy" || reduce) return;
    const id = setInterval(() => setFrame((f) => f + 1), 420);
    return () => clearInterval(id);
  }, [mood, reduce]);

  // Done: cheer for a moment, then go back to watching the pointer.
  useEffect(() => {
    if (mood !== "done") return;
    setCheering(true);
    const id = setTimeout(() => setCheering(false), 4000);
    return () => clearTimeout(id);
  }, [mood]);

  let [name, flip] = pose;
  if (mood === "busy") [name, flip] = [BUSY[frame % BUSY.length], false];
  else if (mood === "error") [name, flip] = ["surprised", false];
  else if (cheering) [name, flip] = ["celebrate", false];
  else if (asleep) [name, flip] = ["sleep", false];

  // It moves only by changing pixel-art frames, never by CSS motion.
  return (
    <div ref={box} className="mascot" aria-hidden="true">
      <img src={`/mascot/${name}.png`} alt="" className={flip ? "flip" : ""} />
    </div>
  );
}
