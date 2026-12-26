// The detection rules and the hair model, ported from the Python app (zones.py, clips.py, timer.py, net.py).
// tests/web_parity.mjs checks that both give the same answers.

export const HABITS = { nails: "Nail biting", hair: "Hair pulling", brows: "Brow or lash pulling" };
export const FPS = 12, FRAMES = 24, SECONDS = FRAMES / FPS;

const EYE_OUT_A = 33, EYE_IN_A = 133, EYE_OUT_B = 263, EYE_IN_B = 362;
const BROW_A = 105, BROW_B = 334, TOP = 10, CHIN = 152, MOUTH = [61, 291, 13, 14];
const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const TIPS = [4, 8, 12, 16, 20], PINCH = [4, 8, 12];
const MAX_PALM = 1.9;

export const MOUTH_R = [0.45, 0.32], BROW_R = [0.32, 0.26], HEAD_C = [0, -0.35], HEAD_R = [1.25, 1.65];

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const mean = pts => [0, 1].map(k => pts.reduce((s, p) => s + p[k], 0) / pts.length);

/** Everything is measured from the face: origin between the eyes, in units of eye distance. */
export class Face {
  constructor(origin, ex, ey, unit) { Object.assign(this, { origin, ex, ey, unit }); }

  static fromPoints(p) {
    const a = p[EYE_OUT_A], b = p[EYE_OUT_B], eye = dist(a, b), height = dist(p[CHIN], p[TOP]);
    const unit = Math.max(eye, 0.5 * height, 1e-3), d = Math.max(eye, 1e-3);
    const ex = [(b[0] - a[0]) / d, (b[1] - a[1]) / d];
    let ey = [-ex[1], ex[0]];
    if (ey[0] * (p[CHIN][0] - p[TOP][0]) + ey[1] * (p[CHIN][1] - p[TOP][1]) < 0) ey = [-ey[0], -ey[1]];
    const f = new Face([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], ex, ey, unit);
    const at = i => f.local(p[i]);
    f.mouth = mean(MOUTH.map(at));
    f.brows = [mean([EYE_OUT_A, EYE_IN_A, BROW_A, BROW_A].map(at)), mean([EYE_OUT_B, EYE_IN_B, BROW_B, BROW_B].map(at))];
    f.oval = OVAL.map(at);
    return f;
  }

  /** An average face in its own coordinates, for recordings that hold only hand points and the mouth. */
  static average(mouth) {
    const f = new Face([0, 0], [1, 0], [0, 1], 1);
    f.mouth = mouth;
    f.brows = [[-0.35, -0.12], [0.35, -0.12]];
    f.oval = OVAL.map((_, i) => {
      const t = 2 * Math.PI * i / OVAL.length;
      return [0.75 * Math.sin(t), 0.32 - 0.97 * Math.cos(t)];
    });
    return f;
  }

  local(q) {
    const x = q[0] - this.origin[0], y = q[1] - this.origin[1];
    return [(x * this.ex[0] + y * this.ex[1]) / this.unit, (x * this.ey[0] + y * this.ey[1]) / this.unit];
  }

  pixel(q) {
    return [0, 1].map(k => this.origin[k] + this.unit * (q[0] * this.ex[k] + q[1] * this.ey[k]));
  }
}

const inEllipse = (q, c, r, size) => ((q[0] - c[0]) / (r[0] * size)) ** 2 + ((q[1] - c[1]) / (r[1] * size)) ** 2 <= 1;

function inPolygon(q, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > q[1]) !== (yj > q[1]) && q[0] < (xj - xi) * (q[1] - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function zoneOfPoint(face, q, size) {
  if (inEllipse(q, face.mouth, MOUTH_R, size)) return "nails";
  if (face.brows.some(c => inEllipse(q, c, BROW_R, size))) return "brows";
  if (inPolygon(q, face.oval)) return "face";
  if (q[1] < face.mouth[1] && inEllipse(q, HEAD_C, HEAD_R, size)) return "hair";
  return null;
}

/** The habit zone each hand is in, or null. hands: lists of 21 [x, y] points. */
export function handZones(face, hands, size = 1) {
  return hands.map(h => {
    if (dist(h[9], h[0]) > MAX_PALM * face.unit) return null;   // far in front of the face
    const zones = Object.fromEntries(TIPS.map(i => [i, zoneOfPoint(face, face.local(h[i]), size)]));
    if (Object.values(zones).includes("nails")) return "nails";
    const count = z => PINCH.filter(i => zones[i] === z).length;
    for (const [z, needed] of [["brows", 1], ["hair", 2], ["face", 1]]) if (count(z) >= needed) return z;
    return null;
  });
}

// One frame as numbers. The browser version only needs what the hair model reads: hand and mouth positions.
const HAND = 64, MOUTH_AT = 128, SIZE = 143;
const clip4 = v => Math.min(4, Math.max(-4, v));

export function encode(face, hands) {
  const v = new Float32Array(SIZE);
  if (!face) return v;
  const near = q => Math.min(...TIPS.map(i => dist(q[i], face.mouth)));
  const local = hands.map(h => h.map(p => face.local(p))).sort((a, b) => near(a) - near(b));
  local.slice(0, 2).forEach((q, i) => {
    v[i * HAND] = 1;
    q.forEach((p, k) => { v[i * HAND + 1 + 2 * k] = clip4(p[0]); v[i * HAND + 2 + 2 * k] = clip4(p[1]); });
  });
  v[MOUTH_AT] = face.mouth[0];
  v[MOUTH_AT + 1] = face.mouth[1];
  return v;
}

/** Two-second clip ending at `end` from [[time, features]], or null if too short. */
export function cut(buffer, end) {
  if (!buffer.length || buffer[0][0] > end - SECONDS + 0.25 || buffer.at(-1)[0] < end - 0.25) return null;
  return Array.from({ length: FRAMES }, (_, i) => {
    const want = end - (FRAMES - 1 - i) / FPS;
    let best = buffer[0];
    for (const b of buffer) if (Math.abs(b[0] - want) < Math.abs(best[0] - want)) best = b;
    return best[1];
  });
}

const IN = SIZE + 10, MID = 32, K = 5;

function conv(x, channels, w, b) {              // x: channels rows of FRAMES values, padding 2, then ReLU
  const out = new Float32Array(MID * FRAMES);
  for (let o = 0; o < MID; o++) {
    const row = out.subarray(o * FRAMES, (o + 1) * FRAMES).fill(b[o]);
    for (let c = 0; c < channels; c++) for (let k = 0; k < K; k++) {
      const weight = w[(o * channels + c) * K + k], shift = k - 2;
      for (let t = Math.max(0, -shift); t < Math.min(FRAMES, FRAMES - shift); t++) row[t] += weight * x[c * FRAMES + t + shift];
    }
    for (let t = 0; t < FRAMES; t++) if (row[t] < 0) row[t] = 0;
  }
  return out;
}

/** Three small networks that vote on "is this hair pulling?" from two seconds of hand movement. */
export class HairNet {
  static IN_ZONE = 0.5;                          // how sure it must be with a hand in the hair zone, and without
  static ALONE = 0.8;

  constructor(buffer) {
    const all = new Float32Array(buffer), sizes = [MID * IN * K, MID, MID * MID * K, MID, 2 * 2 * MID, 2];
    let at = 0;
    this.members = [0, 1, 2].map(() => sizes.map(n => all.subarray(at, at += n)));
    if (at !== all.length) throw new Error("hair model has the wrong size");
  }

  chance(frames) {
    if (frames.at(-1)[0] !== 1) return 0;        // no hand in view
    const x = new Float32Array(IN * FRAMES);
    frames.forEach((v, t) => {
      for (let i = 0; i < 2; i++) {
        for (let c = i * HAND; c < i * HAND + 43; c++) x[c * FRAMES + t] = v[c] / 2;   // no depths
        TIPS.forEach((tip, k) => {
          const at = i * HAND + 1 + 2 * tip;
          x[(SIZE + i * 5 + k) * FRAMES + t] = v[i * HAND] * Math.hypot(v[at] - v[MOUTH_AT], v[at + 1] - v[MOUTH_AT + 1]) / 2;
        });
      }
      x[MOUTH_AT * FRAMES + t] = v[MOUTH_AT] / 2;
      x[(MOUTH_AT + 1) * FRAMES + t] = v[MOUTH_AT + 1] / 2;
    });
    let total = 0;
    for (const [w1, b1, w2, b2, w3, b3] of this.members) {
      const h = conv(conv(x, IN, w1, b1), MID, w2, b2), z = [b3[0], b3[1]];
      for (let c = 0; c < MID; c++) {
        const row = h.subarray(c * FRAMES, (c + 1) * FRAMES), top = Math.max(...row), avg = row.reduce((s, q) => s + q, 0) / FRAMES;
        for (const o of [0, 1]) z[o] += w3[o * 2 * MID + c] * top + w3[o * 2 * MID + MID + c] * avg;
      }
      total += 1 / (1 + Math.exp(z[1] - z[0]));
    }
    return total / 3;
  }
}

/** Combine the zones with the hair model's answer. */
export function addHair(touched, chance) {
  const out = new Set(touched), inZone = out.delete("hair");
  if (!out.has("nails") && chance >= (inZone ? HairNet.IN_ZONE : HairNet.ALONE)) out.add("hair");
  return out;
}

/** Turns a flickering "hand is there" signal into single, calm warnings. */
export class HabitTimer {
  constructor(dwell = 1.5, release = 0.8) { Object.assign(this, { dwell, release, prev: null }); this.reset(); }
  reset() { this.held = 0; this.alarming = false; this.lastTouch = null; }
  get progress() { return Math.min(this.held / this.dwell, 1); }

  update(now, touching) {
    const dt = this.prev === null ? 0 : Math.min(Math.max(now - this.prev, 0), 0.3);
    this.prev = now;
    if (touching) {
      if (this.lastTouch !== null) this.held += dt;
      this.lastTouch = now;
    } else if (this.lastTouch !== null && now - this.lastTouch > this.release) this.reset();
    if (touching && this.held >= this.dwell && !this.alarming) return this.alarming = true;
    return false;
  }
}

/** Replay frames are stored as whole numbers: flag, 21 points, flag, 21 points, mouth. */
export function decodeReplay(row) {
  const v = new Float32Array(SIZE);
  for (let i = 0; i < 2; i++) for (let c = 0; c < 43; c++) v[i * HAND + c] = row[i * 43 + c] / 1000;
  v[MOUTH_AT] = row[86] / 1000;
  v[MOUTH_AT + 1] = row[87] / 1000;
  const hands = [0, 1].filter(i => v[i * HAND] === 1)
    .map(i => Array.from({ length: 21 }, (_, k) => [v[i * HAND + 1 + 2 * k], v[i * HAND + 2 + 2 * k]]));
  return { features: v, hands, mouth: [v[MOUTH_AT], v[MOUTH_AT + 1]] };
}
