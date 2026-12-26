// Checks that web/logic.js gives the same answers as the Python app:  node tests/web_parity.mjs golden.json
import fs from "node:fs";
import { Face, HairNet, HabitTimer, decodeReplay, encode, handZones } from "../web/logic.js";
const read = p => fs.readFileSync(new URL(p, import.meta.url));
const g = JSON.parse(fs.readFileSync(process.argv[2])), bin = read("../web/models/hair.bin");
const net = new HairNet(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
const pad = r => { const v = new Float32Array(143); v.set(r); return v; };
let worst = 0, zones = 0, enc = 0, t = performance.now();
g.x.forEach((x, i) => { worst = Math.max(worst, Math.abs(net.chance(x.map(pad)) - g.chance[i])); });
console.log("clips", g.x.length, "largest difference", worst.toExponential(2), "ms each", ((performance.now() - t) / g.x.length).toFixed(1));
for (const f of g.faces) {
  const face = Face.fromPoints(f.p), e = encode(face, f.h);
  if (JSON.stringify(handZones(face, f.h)) !== JSON.stringify(f.z)) zones++;
  f.e.forEach((v, i) => { if (!(i % 64 >= 43 && i < 128)) enc = Math.max(enc, Math.abs(v - e[i])); });
}
console.log("faces", g.faces.length, "zone mismatches", zones, "encoding difference", enc.toExponential(2));
const r = JSON.parse(read("../web/models/replay.json")), fr = r.frames.map(q => decodeReplay(q).features);
let rep = 0;
g.replay.forEach((p, i) => { if (p !== null) rep = Math.max(rep, Math.abs(p - net.chance(fr.slice(i - 23, i + 1)))); });
console.log("replay frames", g.replay.length, "largest difference", rep.toExponential(2));
const timer = new HabitTimer(0.4); let fired = 0;
for (let i = 0; i < 30; i++) fired += timer.update(i / 12, true);
console.log("timer fires", fired, "time(s)");
if (worst > 1e-3 || zones || enc > 1e-3 || rep > 5e-3 || fired !== 1) { console.error("FAILED"); process.exit(1); }
console.log("OK");
