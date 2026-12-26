import { Face, FPS, HABITS, HEAD_C, HEAD_R, BROW_R, MOUTH_R, HairNet, HabitTimer, addHair, cut, decodeReplay, encode, handZones } from "./logic.js";

const $ = id => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d"), W = view.width, H = view.height;
const COLOR = { nails: "#b3134f", hair: "#1f5fc4", brows: "#2f9e7e" }, INK = "#17324d", MIST = "#dce8f0";
const WATCHED = Object.keys(HABITS);
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]], PALM = [0, 1, 5, 9, 13, 17];
let hair, mode = "replay", dwell = 0.4;

// ---------- drawing ----------

const loop = pts => { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p)); };
const ring = (c, r, from = 0, to = 2 * Math.PI) => Array.from({ length: 61 }, (_, i) => {
  const t = from + (to - from) * i / 60;
  return [c[0] + r[0] * Math.cos(t), c[1] + r[1] * Math.sin(t)];
});

/** The four zones. at: turns face coordinates into canvas pixels. */
function drawZones(face, at, touched, unit) {
  const top = ring(HEAD_C, HEAD_R).filter(p => p[1] < face.mouth[1]).sort((a, b) => Math.atan2(a[0], -a[1]) - Math.atan2(b[0], -b[1]));
  for (const [habit, pts, closed] of [["hair", top, false], ["nails", ring(face.mouth, MOUTH_R), true],
    ...face.brows.map(c => ["brows", ring(c, BROW_R), true])]) {
    const on = touched.has(habit);
    loop(pts.map(at));
    if (closed) ctx.closePath();
    ctx.strokeStyle = COLOR[habit];
    ctx.lineWidth = unit * (on ? 0.05 : 0.022);
    ctx.setLineDash(on ? [] : [unit * 0.07, unit * 0.06]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (on && closed) { ctx.globalAlpha = 0.22; ctx.fillStyle = COLOR[habit]; ctx.fill(); ctx.globalAlpha = 1; }
  }
}

function drawHead(face, at, unit) {
  const fill = (pts, color) => { loop(pts.map(at)); ctx.closePath(); ctx.fillStyle = color; ctx.fill(); };
  const line = (pts, w) => { loop(pts.map(at)); ctx.strokeStyle = INK; ctx.lineWidth = unit * w; ctx.stroke(); };
  ctx.lineCap = ctx.lineJoin = "round";
  fill(ring([0, 2.95], [2.1, 1.35], Math.PI, 2 * Math.PI), "#b9cddb");                    // shoulders
  fill([[-0.36, 1], [0.36, 1], [0.42, 1.85], [-0.42, 1.85]], "#eef4f8");                   // neck
  fill([...ring([0, -0.02], [1.02, 1.2], Math.PI, 2 * Math.PI), [1.08, 1.1], [0.8, 1.3], [-0.8, 1.3], [-1.08, 1.1]], "#86a1b7");
  fill(face.oval, "#fbfdfe");
  fill([...ring([0, 0.05], [0.79, 0.76], Math.PI, 2 * Math.PI), [0.3, -0.42], [-0.35, -0.36]], "#86a1b7");  // fringe
  for (const s of [-1, 1]) {
    line(ring([s * 0.34, -0.07], [0.17, 0.1], Math.PI * 1.15, Math.PI * 1.85), 0.045);
    line(ring([s * 0.33, 0.1], [0.12, 0.08], 0.15 * Math.PI, 0.85 * Math.PI), 0.035);
  }
  line([[0.02, 0.25], [-0.06, 0.45], [0.05, 0.47]], 0.03);
  line(ring([face.mouth[0], face.mouth[1] - 0.05], [0.2, 0.1], 0.1 * Math.PI, 0.9 * Math.PI), 0.045);
}

function drawHand(h, unit, color) {
  ctx.lineCap = ctx.lineJoin = "round";
  for (const [style, wide, grow] of [[INK, 0.215, 0.05], ["#fff", 0.15, 0]]) {
    ctx.strokeStyle = ctx.fillStyle = style;
    ctx.lineWidth = unit * (wide - 0.04);
    loop(PALM.map(i => h[i])); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.lineWidth = unit * wide;
    for (const f of FINGERS) { loop(f.map(i => h[i])); ctx.stroke(); }
  }
  ctx.fillStyle = color || "#9fb6c7";
  for (const f of FINGERS) { ctx.beginPath(); ctx.arc(...h[f[3]], unit * 0.055, 0, 7); ctx.fill(); }
}

function drawPoints(h, unit, color) {
  ctx.lineCap = ctx.lineJoin = "round";
  for (const [style, w] of [[INK, 0.06], ["#fff", 0.03]]) {
    ctx.strokeStyle = style; ctx.lineWidth = unit * w;
    loop(PALM.map(i => h[i])); ctx.closePath(); ctx.stroke();
    for (const f of FINGERS) { loop(f.map(i => h[i])); ctx.stroke(); }
  }
  for (const f of FINGERS) {
    ctx.beginPath(); ctx.arc(...h[f[3]], unit * 0.07, 0, 7);
    ctx.fillStyle = color || INK; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = unit * 0.02; ctx.stroke();
  }
}

// ---------- the panel ----------

const rows = Object.fromEntries([...document.querySelectorAll("[data-habit]")].map(li => [li.dataset.habit, li]));
const percent = p => `${Math.round(100 * p)}%`;
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };

function show({ progress, touched, alarming, chance, hands, nails, status }) {
  for (const h of WATCHED) {
    rows[h].classList.toggle("on", alarming.includes(h) || touched.has(h));
    put(rows[h].querySelector(".say"), alarming.includes(h) ? "Hand down" : touched.has(h) ? "Noticed" : "Not seen");
    rows[h].querySelector("i").style.transform = `scaleX(${progress[h] || 0})`;
  }
  const w = $("warn");
  w.hidden = !alarming.length;
  if (alarming.length) {
    put(w, `${HABITS[alarming[0]]}: hand down`);
    w.style.setProperty("--now", COLOR[alarming[0]]);
  }
  put($("hair-score"), chance === null && hands ? "Watching first" : percent(chance || 0));
  put($("nail-score"), nails);
  put($("status"), status);
}

const newTimers = () => Object.fromEntries(WATCHED.map(h => [h, new HabitTimer(h === "hair" ? dwell : 1.5)]));

/** Runs the timers for one moment and says what to show. */
function judge(timers, now, touched) {
  for (const h of WATCHED) timers[h].update(now, touched.has(h));
  return {
    touched: new Set(WATCHED.filter(h => touched.has(h))),
    progress: Object.fromEntries(WATCHED.map(h => [h, timers[h].progress])),
    alarming: WATCHED.filter(h => timers[h].alarming),
  };
}

// ---------- the recording ----------

const rec = { frames: [], labels: [], chance: [], moments: [], at: 0, playing: false };

async function loadRecording() {
  const get = async (url, kind) => { const r = await fetch(url); if (!r.ok) throw new Error(url); return r[kind](); };
  const [weights, data] = await Promise.all([get("models/hair.bin", "arrayBuffer"), get("models/replay.json", "json")]);
  hair = new HairNet(weights);
  rec.labels = data.labels;
  rec.frames = data.frames.map(row => {
    const f = decodeReplay(row), face = Face.average(f.mouth);
    return { ...f, face, zones: handZones(face, f.hands) };
  });
  drawMoment(0);
  for (let i = 0; i < rec.frames.length; i++) {              // work out the model's answers in small steps
    rec.chance[i] = i < 23 ? null : hair.chance(rec.frames.slice(i - 23, i + 1).map(f => f.features));
    if (i % 12 === 11) await new Promise(r => setTimeout(r));
  }
  judgeRecording();
  drawTrack();
  if (mode === "replay") setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
  drawMoment(rec.at);
}

function judgeRecording() {
  const timers = newTimers();
  rec.moments = rec.frames.map((f, i) => {
    const zones = new Set(f.zones.filter(Boolean)), p = rec.chance[i];
    return judge(timers, i / FPS, p === null ? zones : addHair(zones, p));
  });
}

const LABEL = ["Neither marked", "Hair pulling", "Grooming"];

function drawMoment(i) {
  rec.at = i;
  $("seek").value = i;
  if (mode !== "replay" || !rec.frames.length) return;
  const f = rec.frames[i], m = rec.moments[i] || { touched: new Set(), progress: {}, alarming: [] };
  const unit = H / 4.7, at = p => [W / 2 + p[0] * unit, H * 0.455 + p[1] * unit];
  ctx.fillStyle = MIST; ctx.fillRect(0, 0, W, H);
  drawHead(f.face, at, unit);
  drawZones(f.face, at, m.touched, unit);
  f.hands.forEach((h, k) => drawHand(h.map(at), unit, m.touched.has(f.zones[k]) && COLOR[f.zones[k]]));
  $("seek").setAttribute("aria-valuetext", `${(i / FPS).toFixed(1)} seconds, ${LABEL[rec.labels[i]].toLowerCase()}`);
  show({ ...m, chance: rec.chance[i], nails: "Needs the camera", status: rec.moments.length ? (rec.playing ? "Playing the recording" : "Recording paused") : "Loading the recording" });
}

function runs(values) {                                       // [value, start, end] for each stretch of equal values
  const out = [];
  values.forEach((v, i) => out.length && out.at(-1)[0] === v ? out.at(-1)[2] = i + 1 : out.push([v, i, i + 1]));
  return out;
}

function drawTrack() {
  const n = rec.frames.length, block = (host, cls, a, b, text = "", habit) => {
    const el = document.createElement("b");
    el.className = cls; el.textContent = b - a > 40 ? text : ""; el.title = text;
    el.style.left = `${100 * a / n}%`; el.style.width = `calc(${100 * (b - a) / n}% - 2px)`;
    if (habit) { el.style.setProperty("--c", COLOR[habit]); el.title = `${HABITS[habit]} warning at ${(a / FPS).toFixed(1)} s`; }
    host.append(el);
  };
  $("labels").replaceChildren(); $("fires").replaceChildren();
  for (const [v, a, b] of runs(rec.labels)) if (v) block($("labels"), v === 1 ? "pull" : "groom", a, b, LABEL[v]);
  for (const h of WATCHED) for (const [on, a, b] of runs(rec.moments.map(m => m.alarming.includes(h)))) if (on) block($("fires"), "fire", a, b, "", h);
  const line = rec.chance.map((p, i) => `L${i + 0.5} ${(100 - 96 * (p || 0)).toFixed(1)}`).join("");
  $("curve").innerHTML = `<line x1="0" x2="${n}" y1="52" y2="52"/><path d="M0 100${line}L${n} 100"/>`;
}

let timer;
function setPlaying(on) {
  rec.playing = on;
  clearInterval(timer);
  if (on) timer = setInterval(() => { if (!document.hidden) drawMoment((rec.at + 1) % rec.frames.length); }, 1000 / FPS);
  if (mode === "replay") put($("replay"), on ? "Pause recording" : "Play recording");
}

$("seek").addEventListener("input", e => { if (mode !== "replay") stopCamera(); setPlaying(false); drawMoment(+e.target.value); });
$("plot").addEventListener("pointermove", e => {
  const box = $("plot").getBoundingClientRect(), n = rec.frames.length;
  if (!rec.moments.length) return;
  const i = Math.min(n - 1, Math.max(0, Math.floor((e.clientX - box.left) / box.width * n))), tip = $("tip");
  tip.hidden = false;
  tip.style.left = `${Math.min(box.width - 110, Math.max(110, e.clientX - box.left))}px`;
  put(tip, `${(i / FPS).toFixed(1)} s: ${percent(rec.chance[i] || 0)}, ${LABEL[rec.labels[i]].toLowerCase()}`);
});
$("plot").addEventListener("pointerleave", () => { $("tip").hidden = true; });
$("plot").addEventListener("click", e => {
  const box = $("plot").getBoundingClientRect();
  $("seek").value = Math.floor((e.clientX - box.left) / box.width * rec.frames.length);
  $("seek").dispatchEvent(new Event("input"));
});
$("replay").addEventListener("click", () => {
  if (mode !== "replay") { stopCamera(); setPlaying(true); } else setPlaying(!rec.playing);
  drawMoment(rec.at);
});
$("dwell").addEventListener("change", e => {
  dwell = +e.target.value;
  if (cam.timers) cam.timers.hair.dwell = dwell;
  if (rec.moments.length) { judgeRecording(); drawTrack(); drawMoment(rec.at); }
});

// ---------- the camera ----------

const cam = { video: document.createElement("video"), run: 0 };
cam.video.muted = cam.video.playsInline = true;
let tools;

/** Loads the hand, face, object and nail models, once. */
async function loadTools() {
  const [vision, ort] = await Promise.all([import("./vendor/vision_bundle.mjs"), import("./vendor/ort.wasm.min.mjs")]);
  const files = { wasmLoaderPath: "vendor/vision_wasm_internal.js", wasmBinaryPath: "vendor/vision_wasm_internal.wasm" };
  const base = name => ({ modelAssetPath: `models/${name}`, delegate: "CPU" });
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
  const nails = ort.InferenceSession.create("models/nail_photo.onnx");
  const hands = await vision.HandLandmarker.createFromOptions(files, {
    baseOptions: base("hand.task"), runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.4, minTrackingConfidence: 0.4 });
  const face = await vision.FaceLandmarker.createFromOptions(files, { baseOptions: base("face.task"), runningMode: "VIDEO", numFaces: 1 });
  const objects = await vision.ObjectDetector.createFromOptions(files, {
    baseOptions: base("objects.tflite"), runningMode: "IMAGE", scoreThreshold: 0.35, maxResults: 8,
    categoryAllowlist: ["cup", "bottle", "wine glass", "bowl", "fork", "spoon", "sandwich", "pizza", "apple", "cell phone"] });
  return { hands, face, objects, nails: await nails, Tensor: ort.Tensor };
}

const mouth = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
mouth.canvas.width = 128; mouth.canvas.height = 64;

/** How much the mouth area looks like biting, 0..1. The crop and brightness steps match photo.py. */
async function nailScore(source, face) {
  const s = 128 / (1.7 * face.unit), [x, y] = face.pixel(face.mouth);
  mouth.setTransform(1, 0, 0, 1, 0, 0);
  mouth.fillStyle = "#000"; mouth.fillRect(0, 0, 128, 64);
  mouth.imageSmoothingQuality = "high";
  mouth.setTransform(s, 0, 0, s, 64 - x * s, 32 - y * s);
  mouth.drawImage(source, 0, 0);
  const px = mouth.getImageData(0, 0, 128, 64).data, v = new Float32Array(8192);
  for (let i = 0; i < v.length; i++) v[i] = Math.round(0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2]);
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length);
  for (let i = 0; i < v.length; i++) v[i] = (v[i] - mean) / (sd + 8);
  const { y: out } = await tools.nails.run({ x: new tools.Tensor("float32", v, [1, 1, 64, 128]) });
  return 1 / (1 + Math.exp(-out.data[0]));
}

function heldObject(source, hands) {
  for (const d of tools.objects.detect(source).detections) {
    const b = d.boundingBox;
    if (hands.some(h => h.filter(p => p[0] > b.originX && p[0] < b.originX + b.width && p[1] > b.originY && p[1] < b.originY + b.height).length >= 4))
      return d.categories[0].categoryName;
  }
  return null;
}

async function watch(run) {
  const v = cam.video, w = v.videoWidth, h = v.videoHeight;
  const frame = new OffscreenCanvas(w, h), fc = frame.getContext("2d");
  const scale = Math.max(W / w, H / h), at = p => [W / 2 - (p[0] - w / 2) * scale, H / 2 + (p[1] - h / 2) * scale];   // mirrored
  cam.timers = newTimers();
  let buffer = [], face = null, faceAt = 0, last = 0, looked = -9, seen = -9, held = null;
  while (cam.run === run) {
    await new Promise(r => requestAnimationFrame(r));
    const ms = performance.now(), now = ms / 1000;
    if (cam.run !== run) return;
    if (now - last < 1 / FPS - 0.01 || v.readyState < 2) continue;
    last = now;
    fc.drawImage(v, 0, 0, w, h);
    const px = marks => marks.map(m => [m.x * w, m.y * h]);
    const hands = tools.hands.detectForVideo(frame, ms).landmarks.map(px);
    const faces = tools.face.detectForVideo(frame, ms).faceLandmarks;
    if (faces.length) { face = Face.fromPoints(px(faces[0])); faceAt = now; }
    else if (!hands.length || now - faceAt > 1) face = null;           // a hand can hide the face for a moment
    const zones = face ? handZones(face, hands) : [];
    let touched = new Set(zones.filter(Boolean));
    buffer = [...buffer.slice(-59), [now, encode(face, hands)]];
    const clip = face && hands.length ? cut(buffer, now) : null;
    const chance = clip ? hair.chance(clip) : null;
    if (chance !== null) touched = addHair(touched, chance);
    const near = touched.has("hair") ? hands : hands.filter((_, i) => WATCHED.includes(zones[i]));
    if (near.length && now - looked >= 0.3) {
      looked = now;
      const name = heldObject(frame, near);
      if (name) { held = name; seen = now; }
    }
    const busy = now - seen <= 1.5;
    if (busy) touched = new Set();
    const nails = face && hands.length ? percent(await nailScore(frame, face)) : "No hand in view";
    if (cam.run !== run) return;
    const m = judge(cam.timers, now, touched);
    ctx.save(); ctx.translate(W, 0); ctx.scale(-1, 1);
    ctx.drawImage(frame, (W - w * scale) / 2, (H - h * scale) / 2, w * scale, h * scale);
    ctx.restore();
    if (face) drawZones(face, p => at(face.pixel(p)), m.touched, face.unit * scale);
    hands.forEach((q, i) => drawPoints(q.map(at), (face ? face.unit : w / 8) * scale, m.touched.has(zones[i]) && COLOR[zones[i]]));
    show({ ...m, chance, hands: face && hands.length, nails, status: busy ? `Staying quiet: ${held} in hand` : face ? "Watching" : "No face in view" });
  }
}

const say = text => { $("load").hidden = !text; put($("load"), text || ""); };

async function startCamera() {
  const run = ++cam.run;
  $("camera").disabled = true;
  setPlaying(false);
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new DOMException("", "NotFoundError");
    say("Allow the camera when your browser asks");
    cam.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
    cam.video.srcObject = cam.stream;
    await cam.video.play();
    say("Downloading the models. This happens once.");
    tools ??= await loadTools();
    mode = "camera";
    cam.stream.getVideoTracks()[0].addEventListener("ended", () => { if (mode === "camera") { stopCamera(); drawMoment(rec.at); } });
    put($("camera"), "Stop camera");
    put($("replay"), "Show recording");
    say("");
    watch(run).catch(e => fail(e, run));
  } catch (e) { fail(e, run); }
  $("camera").disabled = false;
}

function fail(e, run) {
  if (cam.run !== run) return;
  console.error(e);
  stopCamera();
  drawMoment(rec.at);
  $("note").textContent = {
    NotAllowedError: "The camera is blocked for this page. Allow it in your browser's address bar, then try again.",
    NotFoundError: "No camera found. Connect one and try again, or watch the recording.",
    NotReadableError: "Another app is using the camera. Close it and try again.",
  }[e.name] || "The camera demo couldn't start in this browser. Reload the page, or try a recent Chrome, Edge or Firefox.";
}

function stopCamera() {
  cam.run++;
  cam.stream?.getTracks().forEach(t => t.stop());
  cam.stream = cam.timers = null;
  cam.video.srcObject = null;
  mode = "replay";
  say("");
  put($("camera"), "Use my camera");
  put($("replay"), rec.playing ? "Pause recording" : "Play recording");
}

$("camera").addEventListener("click", () => {
  if (mode === "camera") { stopCamera(); drawMoment(rec.at); } else startCamera();
});

loadRecording().catch(e => { console.error(e); put($("status"), "The recording couldn't load. Reload the page to try again."); });
