/*
 * Input-plane ablation for the Claustrophobia champion.
 *
 * Zeroes one of the 16 input planes at a time and measures how far the outputs
 * move: KL(baseline || ablated) on the policy head, and mean |delta| on the
 * value head. A plane whose removal barely moves either output is not carrying
 * signal -- the same test that showed CAT was dead weight in our own eval.
 *
 * Reports policy and value separately: a plane can matter a great deal for
 * move selection while being nearly irrelevant to position evaluation, and we
 * care about the policy column when deciding what to feed a move-ordering head.
 */
import { createRequire } from 'node:module';
import path from 'node:path';
import { spawn } from 'node:child_process';
import readline from 'node:readline';

const REPO = 'C:/gitProjects/Quoridor best AI';
const KA_NATIVE = path.join(REPO, 'training/tools/ka_teacher/native_runtime');
const MODEL = path.join(REPO, 'training/tools/claustro_teacher/native_runtime/claustro_champion_b4.onnx');
const ENCODER = path.join(REPO, 'training/external_sources/claustrophobia/repo/target/release/claustro_encode_worker.exe');

const PLANE_NAMES = [
  'OWN_PAWN', 'OPP_PAWN', 'H_WALL', 'V_WALL',
  'OWN_WALLS_LEFT', 'OPP_WALLS_LEFT', 'SIDE_TO_MOVE',
  'OWN_DIST', 'OPP_DIST', 'OWN_PATH', 'OPP_PATH',
  'LEGAL_H', 'LEGAL_V', 'DIST_DIFF', 'OWN_DIST_THREAT', 'OPP_DIST_THREAT',
];
const PLANE_SIZE = 81;
const PLANES = 16;
const FEAT = PLANES * PLANE_SIZE;
const B = 4;

// Varied positions: opening, race, walled midgame, endgame-ish.
const POSITIONS = [
  [], ['e2'], ['e2', 'e8'], ['e2', 'e8', 'e3'],
  ['e2', 'e8', 'e3', 'e7', 'e4', 'e6'],
  ['e2', 'e8', 'e3', 'e7', 'e4', 'e6', 'd4', 'd6'],
  ['e2', 'e8', 'a1h', 'c1h', 'e1h', 'g1h'],
  ['e2', 'e8', 'e3', 'e7', 'd3h', 'f5v', 'c2h', 'g6h'],
  ['e2', 'e8', 'e3', 'e7', 'e4', 'e6', 'e5', 'd6', 'f5', 'c6'],
  ['e2', 'e8', 'd3h', 'f3h', 'b3h', 'h3h', 'd6h', 'f6h'],
  ['e2', 'e8', 'e3', 'e7', 'c4v', 'g4v', 'c6v', 'g6v'],
  ['e2', 'e8', 'e3', 'e7', 'e4', 'e6', 'd4h', 'e6h'],
];

function encodeAll(lines) {
  return new Promise((resolve, reject) => {
    const p = spawn(ENCODER, [], { stdio: ['pipe', 'pipe', 'inherit'] });
    const out = [];
    const rl = readline.createInterface({ input: p.stdout, crlfDelay: Infinity });
    rl.on('line', (l) => {
      const d = JSON.parse(l);
      if (d.ok) out.push(d);
      if (out.length === lines.length) { p.stdin.end(); resolve(out); }
    });
    p.on('error', reject);
    for (const mv of lines) {
      p.stdin.write(JSON.stringify({ id: 'x', moves: mv }) + '\n');
    }
  });
}

function softmax(a) {
  const m = Math.max(...a);
  const e = a.map((v) => Math.exp(v - m));
  const s = e.reduce((x, y) => x + y, 0);
  return e.map((v) => v / s);
}

function kl(p, q) {
  let acc = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 1e-9) acc += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12));
  }
  return acc;
}

const require = createRequire(path.join(KA_NATIVE, 'package.json'));
const ort = require('onnxruntime-node');

const encoded = await encodeAll(POSITIONS);
console.log(`encoded ${encoded.length} positions`);
const session = await ort.InferenceSession.create(MODEL);

async function run(feats) {
  // feats: array of Float32Array(FEAT); pad to batch B
  const results = [];
  for (let off = 0; off < feats.length; off += B) {
    const packed = new Float32Array(B * FEAT);
    const count = Math.min(B, feats.length - off);
    for (let r = 0; r < count; r++) packed.set(feats[off + r], r * FEAT);
    const o = await session.run({ features: new ort.Tensor('float32', packed, [B, 16, 9, 9]) }, ['policy', 'value_stm']);
    for (let r = 0; r < count; r++) {
      results.push({
        policy: softmax(Array.from(o.policy.data.slice(r * 209, (r + 1) * 209))),
        value: Number(o.value_stm.data[r]),
      });
    }
  }
  return results;
}

const base = encoded.map((d) => Float32Array.from(d.features));
const baseline = await run(base);

const rows = [];
for (let plane = 0; plane < PLANES; plane++) {
  const ab = base.map((f) => {
    const c = Float32Array.from(f);
    c.fill(0, plane * PLANE_SIZE, (plane + 1) * PLANE_SIZE);
    return c;
  });
  const out = await run(ab);
  let klSum = 0, vSum = 0, top1Changed = 0;
  for (let i = 0; i < out.length; i++) {
    klSum += kl(baseline[i].policy, out[i].policy);
    vSum += Math.abs(baseline[i].value - out[i].value);
    const a = baseline[i].policy.indexOf(Math.max(...baseline[i].policy));
    const b = out[i].policy.indexOf(Math.max(...out[i].policy));
    if (a !== b) top1Changed++;
  }
  rows.push({
    plane, name: PLANE_NAMES[plane],
    policyKL: klSum / out.length,
    valueDelta: vSum / out.length,
    top1Changed,
  });
}

rows.sort((a, b) => b.policyKL - a.policyKL);
console.log('\nplane                 policy_KL   value_delta   top1_flips/' + POSITIONS.length);
for (const r of rows) {
  console.log(
    `${String(r.plane).padStart(2)} ${r.name.padEnd(16)} ${r.policyKL.toFixed(5).padStart(10)} ${r.valueDelta.toFixed(5).padStart(12)} ${String(r.top1Changed).padStart(10)}`,
  );
}
