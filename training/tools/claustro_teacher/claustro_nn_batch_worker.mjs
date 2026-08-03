#!/usr/bin/env node
/**
 * Persistent batched Claustrophobia champion teacher (Ka DirectML pattern).
 *
 * Encode: sibling Rust worker (exact STM 16x9x9 features).
 * Forward: fixed-batch ONNX via onnxruntime-node DirectML on AMD GPU.
 *
 * Protocol: one JSON request per stdin line, one JSON response per stdout line.
 *   {"id":"...","positions":[{"id":"...","moves":["e2",...]}, ...]}
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..', '..');
const NATIVE = path.join(HERE, 'native_runtime');
const KA_NATIVE = path.join(ROOT, 'training', 'tools', 'ka_teacher', 'native_runtime');
const SCHEMA = 'claustro-nn-batch-v1';
const FEAT_LEN = 16 * 9 * 9;
// Champion policy head width (move slots). Verified against the ONNX graph:
// outputs are policy[B,209], value_stm[B,1], aux[B,2].
const POLICY_LEN = 209;

function parseArgs(argv) {
  const out = {
    backend: 'directml',
    modelBatch: 4,
    deviceId: 1,
    model: null,
    encodeBin: null,
    threads: 1,
    encodeWorkers: 4,
    policyTop: 0,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--backend') out.backend = String(argv[++i] || '');
    else if (arg === '--model-batch') out.modelBatch = Number(argv[++i]);
    else if (arg === '--device-id') out.deviceId = Number(argv[++i]);
    else if (arg === '--model') out.model = path.resolve(String(argv[++i] || ''));
    else if (arg === '--encode-bin') out.encodeBin = path.resolve(String(argv[++i] || ''));
    else if (arg === '--threads') out.threads = Number(argv[++i]);
    else if (arg === '--encode-workers') out.encodeWorkers = Number(argv[++i]);
    else if (arg === '--policy-top') out.policyTop = Number(argv[++i]);
    else throw new Error(`unknown argument: ${arg}`);
  }
  if (!['directml', 'cpu'].includes(out.backend)) {
    throw new Error('--backend must be directml or cpu');
  }
  // FirePro M5100 DirectML: peak ~256 pos/s; hangs (887A0006) become common above ~384–448.
  if (!Number.isInteger(out.modelBatch) || out.modelBatch < 1 || out.modelBatch > 384) {
    throw new Error('--model-batch must be an integer in 1..384 (AMD 2GB: prefer 256)');
  }
  if (!Number.isInteger(out.encodeWorkers) || out.encodeWorkers < 1 || out.encodeWorkers > 16) {
    throw new Error('--encode-workers must be an integer in 1..16');
  }
  // 0 = don't read the policy head at all (value-only distillation, the
  // original behaviour). Otherwise keep the K highest-probability move slots
  // per position; 209 raw floats per row would be ~2.8 GB of JSON over the
  // full teacher set, and the tail is uniformly negligible for move ordering.
  if (!Number.isInteger(out.policyTop) || out.policyTop < 0 || out.policyTop > POLICY_LEN) {
    throw new Error(`--policy-top must be an integer in 0..${POLICY_LEN}`);
  }
  return out;
}

function resolveEncodeBin(explicit) {
  if (explicit && fs.existsSync(explicit)) return explicit;
  const candidates = [
    path.join(ROOT, 'training', 'external_sources', 'claustrophobia', 'repo', 'target', 'release', 'claustro_encode_worker.exe'),
    path.join(ROOT, 'training', 'tools', 'claustro_teacher', 'native_runtime', 'claustro_encode_worker.exe'),
  ];
  for (const c of candidates) if (fs.existsSync(c)) return c;
  throw new Error('missing claustro_encode_worker.exe — build it first');
}

function resolveOrt() {
  for (const base of [NATIVE, KA_NATIVE]) {
    const pkg = path.join(base, 'package.json');
    if (fs.existsSync(pkg)) {
      const require = createRequire(pkg);
      return require('onnxruntime-node');
    }
  }
  throw new Error('onnxruntime-node not found (expected under ka_teacher/native_runtime)');
}

class EncodeWorker {
  constructor(binPath) {
    this.proc = spawn(binPath, [], { stdio: ['pipe', 'pipe', 'pipe'] });
    this.stdout = readline.createInterface({ input: this.proc.stdout, crlfDelay: Infinity });
    this.queue = [];
    this.ready = false;
    this.proc.stderr.setEncoding('utf8');
    this.proc.stderr.on('data', (chunk) => {
      const text = String(chunk);
      if (text.includes('claustro_encode_worker ready')) this.ready = true;
      process.stderr.write(text);
    });
    this.stdout.on('line', (line) => {
      const waiter = this.queue.shift();
      if (!waiter) return;
      try {
        waiter.resolve(JSON.parse(line));
      } catch (err) {
        waiter.reject(err);
      }
    });
    this.proc.on('exit', (code) => {
      while (this.queue.length) {
        this.queue.shift().reject(new Error(`encode worker exited code=${code}`));
      }
    });
  }

  async waitReady(timeoutMs = 30000) {
    const start = Date.now();
    while (!this.ready) {
      if (Date.now() - start > timeoutMs) throw new Error('encode worker ready timeout');
      await new Promise((r) => setTimeout(r, 20));
    }
  }

  request(payload) {
    return new Promise((resolve, reject) => {
      this.queue.push({ resolve, reject });
      this.proc.stdin.write(`${JSON.stringify(payload)}\n`);
    });
  }

  close() {
    try { this.proc.stdin.end(); } catch {}
    try { this.proc.kill(); } catch {}
  }
}

async function buildRuntime(args) {
  const ort = resolveOrt();
  const fixed = path.join(NATIVE, `claustro_champion_b${args.modelBatch}.onnx`);
  const dyn = path.join(NATIVE, 'claustro_champion_dyn.onnx');
  const modelPath = args.model
    || (fs.existsSync(fixed) ? fixed : dyn);
  if (!fs.existsSync(modelPath)) throw new Error(`missing ONNX model: ${modelPath}`);
  const modelBytes = fs.readFileSync(modelPath);
  const weightsSha256 = crypto.createHash('sha256').update(modelBytes).digest('hex');
  const executionProviders = args.backend === 'directml'
    ? [{ name: 'dml', deviceId: args.deviceId }]
    : ['cpu'];
  const session = await ort.InferenceSession.create(modelPath, {
    executionProviders,
    executionMode: 'sequential',
    intraOpNumThreads: args.threads,
    interOpNumThreads: 1,
    enableMemPattern: args.backend !== 'directml',
    graphOptimizationLevel: 'all',
  });
  const encodeBin = resolveEncodeBin(args.encodeBin);
  const encoders = [];
  for (let i = 0; i < args.encodeWorkers; i += 1) {
    const enc = new EncodeWorker(encodeBin);
    await enc.waitReady();
    encoders.push(enc);
  }
  return {
    ort,
    session,
    encoders,
    encodeWorkers: args.encodeWorkers,
    modelBatch: args.modelBatch,
    policyTop: args.policyTop,
    backend: args.backend === 'directml' ? `directml:${args.deviceId}` : 'onnx-cpu',
    modelPath,
    weightsSha256,
  };
}

async function encodePositions(encoders, positions) {
  // Parallel movegen/encode across encode workers; eval stays a single batched
  // DirectML forward afterward.
  const prepared = new Array(positions.length);
  const rejected = [];
  let cursor = 0;
  async function runWorker(enc) {
    while (true) {
      const index = cursor;
      cursor += 1;
      if (index >= positions.length) return;
      const position = positions[index];
      const id = position?.id ?? index;
      try {
        const encRes = await enc.request({
          id: String(id),
          moves: position.moves || [],
          state: position.state,
        });
        if (!encRes.ok) {
          rejected.push({ id, error: String(encRes.error || 'encode failed') });
          prepared[index] = null;
          continue;
        }
        if (!Array.isArray(encRes.features) || encRes.features.length !== FEAT_LEN) {
          rejected.push({ id, error: `bad feature length ${encRes.features?.length}` });
          prepared[index] = null;
          continue;
        }
        prepared[index] = {
          id,
          features: Float32Array.from(encRes.features),
          side: encRes.side,
          ply: encRes.ply,
          moves: position.moves || [],
          state: position.state,
          // Legal moves in the champion's index space, so callers can restrict
          // the policy to moves that actually exist in the position instead of
          // carrying the head's near-zero mass on illegal slots.
          legal: encRes.legal,
        };
      } catch (err) {
        rejected.push({ id, error: String(err?.message || err) });
        prepared[index] = null;
      }
    }
  }
  await Promise.all(encoders.map((enc) => runWorker(enc)));
  return {
    prepared: prepared.filter(Boolean),
    rejected,
  };
}

async function evaluateRequest(runtime, request) {
  if (!request || !Array.isArray(request.positions) || request.positions.length === 0) {
    throw new Error('request.positions must be a non-empty array');
  }
  const started = performance.now();
  const { prepared, rejected } = await encodePositions(runtime.encoders, request.positions);
  const preparedAt = performance.now();
  const rows = [];
  const B = runtime.modelBatch;
  for (let offset = 0; offset < prepared.length; offset += B) {
    const count = Math.min(B, prepared.length - offset);
    const packed = new Float32Array(B * FEAT_LEN);
    for (let row = 0; row < count; row += 1) {
      packed.set(prepared[offset + row].features, row * FEAT_LEN);
    }
    const feeds = {
      features: new runtime.ort.Tensor('float32', packed, [B, 16, 9, 9]),
    };
    const wantPolicy = runtime.policyTop > 0;
    const output = await runtime.session.run(
      feeds,
      wantPolicy ? ['value_stm', 'policy'] : ['value_stm'],
    );
    const values = output.value_stm.data;
    const policy = wantPolicy ? output.policy.data : null;
    for (let row = 0; row < count; row += 1) {
      const value = Number(values[row]);
      if (!Number.isFinite(value) || value < -1 || value > 1) {
        throw new Error(`non-finite/out-of-range Claustro value at row ${row}`);
      }
      const item = prepared[offset + row];
      const out = {
        id: item.id,
        ply: item.ply,
        side_to_move: item.side,
        value_stm: value,
      };
      if (item.legal) {
        out.legal = item.legal;
      }
      if (wantPolicy) {
        // The head emits logits; softmax here so the stored top-K carries real
        // probability mass and `policy_tail` says exactly how much was dropped.
        const base = row * POLICY_LEN;
        let max = -Infinity;
        for (let k = 0; k < POLICY_LEN; k += 1) {
          const v = Number(policy[base + k]);
          if (!Number.isFinite(v)) throw new Error(`non-finite Claustro policy at row ${row} slot ${k}`);
          if (v > max) max = v;
        }
        const probs = new Float64Array(POLICY_LEN);
        let sum = 0;
        for (let k = 0; k < POLICY_LEN; k += 1) {
          const e = Math.exp(Number(policy[base + k]) - max);
          probs[k] = e;
          sum += e;
        }
        const order = Array.from({ length: POLICY_LEN }, (_, k) => k)
          .sort((a, b) => probs[b] - probs[a])
          .slice(0, runtime.policyTop);
        let kept = 0;
        const idx = [];
        const pr = [];
        for (const k of order) {
          const p = probs[k] / sum;
          kept += p;
          idx.push(k);
          pr.push(Number(p.toFixed(6)));
        }
        out.policy_idx = idx;
        out.policy_prob = pr;
        out.policy_tail = Number(Math.max(0, 1 - kept).toFixed(6));
      }
      rows.push(out);
    }
  }
  return {
    schema: SCHEMA,
    id: request.id ?? null,
    ok: true,
    backend: runtime.backend,
    checkpoint: runtime.modelPath,
    weights_sha256: runtime.weightsSha256,
    rows,
    rejected,
    timings_ms: {
      prepare: preparedAt - started,
      inference: performance.now() - preparedAt,
      encode_workers: runtime.encodeWorkers,
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const runtime = await buildRuntime(args);
  process.stderr.write(
    `claustro_nn_batch_worker ready backend=${runtime.backend} modelBatch=${runtime.modelBatch} encodeWorkers=${runtime.encodeWorkers} checkpoint=${runtime.modelPath}\n`,
  );
  const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of input) {
    if (!line.trim()) continue;
    let request;
    try {
      request = JSON.parse(line);
      const response = await evaluateRequest(runtime, request);
      process.stdout.write(`${JSON.stringify(response)}\n`);
    } catch (error) {
      process.stdout.write(`${JSON.stringify({
        schema: SCHEMA,
        id: request?.id ?? null,
        ok: false,
        error: String(error?.message || error),
      })}\n`);
    }
  }
  for (const enc of runtime.encoders) enc.close();
}

main().catch((error) => {
  process.stderr.write(`${String(error?.stack || error)}\n`);
  process.exitCode = 1;
});
