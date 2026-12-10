import { norm } from "./profile.js";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface } from "node:readline";
import { resolve } from "node:path";

export interface Options {
  "execution.mode"?: "auto" | "prefer.cpu" | "require.gpu";
  "batch.bytes"?: number;
  "python.exe"?: string;
  "python.worker"?: string;
}
export interface Result {
  covered: number;
  total: number;
  rate: number;
  backend: "webgpu" | "python.gpu.ipc" | "cpu";
  batches: number;
  bytes: number;
  device?: string;
  "fallback.reason"?: string;
}
export interface Sums { values: number[]; backend: "python.gpu.ipc" | "cpu"; device?: string; bytes: number; "fallback.reason"?: string }
interface Buf { mapAsync(mode: number): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy?(): void; }
interface Queue { writeBuffer(buf: Buf, offset: number, data: ArrayBufferView): void; submit(commands: unknown[]): void; }
interface Device {
  queue: Queue;
  createBuffer(descriptor: { size: number; usage: number; mappedAtCreation?: boolean }): Buf;
  createShaderModule(descriptor: { code: string }): unknown;
  createComputePipeline(descriptor: unknown): { getBindGroupLayout(index: number): unknown };
  createBindGroup(descriptor: unknown): unknown;
  createCommandEncoder(): { beginComputePass(): { setPipeline(pipe: unknown): void; setBindGroup(index: number, group: unknown): void; dispatchWorkgroups(x: number): void; end(): void }; copyBufferToBuffer(src: Buf, off: number, dst: Buf, pos: number, size: number): void; finish(): unknown };
  destroy?(): void;
}
interface Adapter { requestDevice(): Promise<Device>; }
interface Api { requestAdapter(): Promise<Adapter | null>; }
interface Ref { ref?(): void; unref?(): void }
const usage = { read: 1, source: 4, target: 8, uniform: 64, storage: 128 }, read = 1;

/** Byte-batched coverage executor with optional WebGPU and deterministic CPU fallback. */
export class Executor {
  private dev?: Device;
  private child?: ChildProcessWithoutNullStreams;
  private ready?: Promise<{ device: string }>;
  private seq = 0;
  private pending?: { id: number; resolve: (value: Record<string, unknown>) => void; reject: (error: Error) => void };
  constructor(readonly opts: Options = {}) {
    const size = opts["batch.bytes"] ?? 8 * 1024 * 1024;
    if (!Number.isSafeInteger(size) || size < 4096) throw new Error("batch.bytes must be an integer of at least 4096.");
  }

  async coverage(input: string[], known: Iterable<string>): Promise<Result> {
    const words = input.map(norm), lexicon = new Set([...known].map(norm));
    if (this.opts["execution.mode"] === "prefer.cpu") return this.cpu(words, lexicon, "CPU requested.");
    const api = (globalThis as unknown as { navigator?: { gpu?: Api } }).navigator?.gpu;
    if (!api) {
      try { return await this.python(words, lexicon); }
      catch (error) {
        const reason = error instanceof Error ? error.message : String(error);
        if (this.opts["execution.mode"] === "require.gpu") throw new Error(`GPU coverage failed: ${reason}`);
        return this.cpu(words, lexicon, reason);
      }
    }
    try {
      if (!this.dev) {
        const adapter = await api.requestAdapter();
        if (!adapter) throw new Error("No WebGPU adapter was available.");
        this.dev = await adapter.requestDevice();
      }
      return await this.webgpu(words, lexicon, this.dev);
    } catch (error) {
      this.dev?.destroy?.(); this.dev = undefined;
      try { return await this.python(words, lexicon); }
      catch (fault) {
        const reason = `${error instanceof Error ? error.message : String(error)}; Python wgpu IPC: ${fault instanceof Error ? fault.message : String(fault)}`;
        if (this.opts["execution.mode"] === "require.gpu") throw new Error(`GPU coverage failed: ${reason}`);
        return this.cpu(words, lexicon, reason);
      }
    }
  }

  /** Reduces a row-major float matrix on the GPU; callers keep string matching and state commits on CPU. */
  async sums(data: Float32Array, width: number): Promise<Sums> {
    if (!Number.isSafeInteger(width) || width < 1 || data.length % width !== 0) throw new Error("GPU sum input must contain complete rows with positive width.");
    const rows = data.length / width;
    if (this.opts["execution.mode"] === "prefer.cpu") {
      const values: number[] = [];
      for (let row = 0; row < rows; row++) { let sum = 0; for (let col = 0; col < width; col++) sum += data[row * width + col]; values.push(sum); }
      return { values, backend: "cpu", bytes: data.byteLength };
    }
    if (!rows) return { values: [], backend: "python.gpu.ipc", device: (await this.start()).device, bytes: 0 };
    try {
      const reply = await this.request({ op: "sum", rows, width, values: Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString("base64") });
      if (reply.error) throw new Error(String(reply.error));
      if (!Array.isArray(reply.values) || reply.values.length !== rows) throw new Error("GPU sum worker returned an invalid row count.");
      return { values: reply.values.map(Number), backend: "python.gpu.ipc", device: String((await this.ready)!.device), bytes: Number(reply.bytes) };
    } catch (error) {
      if (this.opts["execution.mode"] === "require.gpu") throw error;
      const values: number[] = [];
      for (let row = 0; row < rows; row++) { let sum = 0; for (let col = 0; col < width; col++) sum += data[row * width + col]; values.push(sum); }
      return { values, backend: "cpu", bytes: data.byteLength, "fallback.reason": error instanceof Error ? error.message : String(error) };
    }
  }

  async close() {
    if (!this.child) return;
    try { await this.request({ op: "close" }); } catch { /* Worker may already be gone. */ }
    this.child.kill(); this.child = undefined; this.ready = undefined;
  }

  private async python(words: string[], lexicon: Set<string>): Promise<Result> {
    const keys = [...lexicon].map(hash).sort(order), table = new Uint32Array(keys.length * 2);
    for (let i = 0; i < keys.length; i++) { table[i * 2] = keys[i][0]; table[i * 2 + 1] = keys[i][1]; }
    const rows = new Uint32Array(words.length * 2);
    for (let i = 0; i < words.length; i++) { const pair = hash(words[i]); rows[i * 2] = pair[0]; rows[i * 2 + 1] = pair[1]; }
    const reply = await this.request({ op: "coverage", "token.count": words.length, "key.count": keys.length, "batch.bytes": this.opts["batch.bytes"] ?? 8 * 1024 * 1024, tokens: buffer(rows).toString("base64"), keys: buffer(table).toString("base64") });
    if (reply.error) throw new Error(String(reply.error));
    return { covered: Number(reply.covered), total: words.length, rate: Number(reply.covered) / Math.max(1, words.length), backend: "python.gpu.ipc", batches: Number(reply.batches), bytes: Number(reply.bytes), device: String((await this.ready)!.device) };
  }

  private async request(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    await this.start(); const id = ++this.seq;
    this.ref();
    return new Promise((finish, reject) => {
      if (this.pending) { this.unref(); reject(new Error("Python GPU worker only accepts one in-flight request.")); return; }
      this.pending = { id, resolve: value => { this.unref(); finish(value); }, reject: error => { this.unref(); reject(error); } };
      this.child!.stdin.write(`${JSON.stringify({ id, ...payload })}\n`, error => {
        if (error) { this.pending = undefined; this.unref(); reject(error); }
      });
    });
  }

  private async start(): Promise<{ device: string }> {
    if (this.ready) return this.ready;
    const py = this.opts["python.exe"] ?? process.env["UEP.PYTHON"] ?? resolve(".venv/Scripts/python.exe");
    const file = this.opts["python.worker"] ?? resolve("scripts/benchmark/gpu.worker.py");
    this.child = spawn(py, [file], { stdio: ["pipe", "pipe", "pipe"] });
    this.ref();
    this.child.stderr.on("data", () => {});
    this.ready = new Promise((finish, reject) => {
      const lines = createInterface({ input: this.child!.stdout }); let started = false;
      lines.on("line", line => {
        let msg: Record<string, unknown>;
        try { msg = JSON.parse(line) as Record<string, unknown>; }
        catch (error) { reject(error instanceof Error ? error : new Error(String(error))); return; }
        if (msg.type === "ready") { started = true; finish({ device: String(msg.device ?? "unknown GPU") }); this.unref(); return; }
        if (msg.type === "unavailable") { reject(new Error(String(msg.error ?? "Python wgpu did not find a GPU."))); this.unref(); return; }
        if (this.pending && Number(msg.id) === this.pending.id) {
          const item = this.pending; this.pending = undefined;
          if (msg.error) item.reject(new Error(String(msg.error))); else item.resolve(msg);
        }
      });
      this.child!.once("error", error => { if (!started) reject(error); this.pending?.reject(error); this.pending = undefined; this.unref(); });
      this.child!.once("close", code => { const error = new Error(`Python GPU worker exited with code ${code}.`); if (!started) reject(error); this.pending?.reject(error); this.pending = undefined; this.unref(); });
    });
    return this.ready;
  }

  private ref(){this.child?.ref();(this.child?.stdin as Ref|undefined)?.ref?.();(this.child?.stdout as Ref|undefined)?.ref?.();(this.child?.stderr as Ref|undefined)?.ref?.();}
  private unref(){this.child?.unref();(this.child?.stdin as Ref|undefined)?.unref?.();(this.child?.stdout as Ref|undefined)?.unref?.();(this.child?.stderr as Ref|undefined)?.unref?.();}

  private cpu(words: string[], lexicon: Set<string>, reason?: string): Result {
    const size = Math.max(1, Math.floor((this.opts["batch.bytes"] ?? 8 * 1024 * 1024) / 12)); let count = 0, batches = 0;
    for (let start = 0; start < words.length; start += size) { for (const word of words.slice(start, start + size)) if (lexicon.has(word)) count++; batches++; }
    return { covered: count, total: words.length, rate: count / Math.max(1, words.length), backend: "cpu", batches, bytes: words.length * 12, ...(reason ? { "fallback.reason": reason } : {}) };
  }

  private async webgpu(words: string[], lexicon: Set<string>, dev: Device): Promise<Result> {
    const keys = [...lexicon].map(hash).sort(order), size = keys.length * 8, max = this.opts["batch.bytes"] ?? 8 * 1024 * 1024;
    if (!words.length) return { covered: 0, total: 0, rate: 0, backend: "webgpu", batches: 0, bytes: 0 };
    if (!keys.length) throw new Error("GPU coverage requires a nonempty lexicon.");
    if (size + 12 > max) throw new Error("Normalized lexicon exceeds the configured GPU batch byte budget.");
    const per = Math.max(1, Math.floor((max - size) / 12)), flat = new Uint32Array(keys.length * 2);
    for (let i = 0; i < keys.length; i++) { flat[i * 2] = keys[i][0]; flat[i * 2 + 1] = keys[i][1]; }
    const lookup = dev.createBuffer({ size: Math.max(8, flat.byteLength), usage: usage.storage | usage.target }); dev.queue.writeBuffer(lookup, 0, flat);
    const mod = dev.createShaderModule({ code: shader }), pipe = dev.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
    let count = 0, batches = 0, bytes = size;
    for (let start = 0; start < words.length; start += per) {
      const chunk = words.slice(start, start + per), data = new Uint32Array(chunk.length * 2);
      for (let i = 0; i < chunk.length; i++) { const pair = hash(chunk[i]); data[i * 2] = pair[0]; data[i * 2 + 1] = pair[1]; }
      const size = Math.max(4, chunk.length * 4), input = dev.createBuffer({ size: Math.max(8, data.byteLength), usage: usage.storage | usage.target }), out = dev.createBuffer({ size, usage: usage.storage | usage.source }), view = dev.createBuffer({ size, usage: usage.read | usage.target }), params = dev.createBuffer({ size: 8, usage: usage.uniform | usage.target });
      dev.queue.writeBuffer(input, 0, data); dev.queue.writeBuffer(params, 0, new Uint32Array([chunk.length, keys.length]));
      const group = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: lookup } }, { binding: 2, resource: { buffer: out } }, { binding: 3, resource: { buffer: params } }] });
      const enc = dev.createCommandEncoder(), pass = enc.beginComputePass(); pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(chunk.length / 64)); pass.end(); enc.copyBufferToBuffer(out, 0, view, 0, chunk.length * 4); dev.queue.submit([enc.finish()]);
      await view.mapAsync(read); const flags = new Uint32Array(view.getMappedRange().slice(0)); for (const flag of flags) count += flag; view.unmap();
      input.destroy?.(); out.destroy?.(); view.destroy?.(); params.destroy?.(); batches++; bytes += data.byteLength + chunk.length * 4;
    }
    lookup.destroy?.(); return { covered: count, total: words.length, rate: count / Math.max(1, words.length), backend: "webgpu", batches, bytes };
  }
}

function hash(text: string): [number, number] {
  let a = 2166136261, b = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) { const code = text.charCodeAt(i); a = Math.imul(a ^ code, 16777619) >>> 0; b = Math.imul(b ^ code, 2246822519) >>> 0; }
  return [a, b];
}
function buffer(data: Uint32Array) { return Buffer.from(data.buffer, data.byteOffset, data.byteLength); }
function order(a: [number, number], b: [number, number]) { return a[0] - b[0] || a[1] - b[1]; }
const shader = `
struct Params { tokens:u32, keys:u32 };
@group(0) @binding(0) var<storage,read> tokens:array<u32>;
@group(0) @binding(1) var<storage,read> keys:array<u32>;
@group(0) @binding(2) var<storage,read_write> output:array<u32>;
@group(0) @binding(3) var<uniform> params:Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i>=params.tokens){return;}
  let a=tokens[i*2u];let b=tokens[i*2u+1u];var low=0u;var high=params.keys;
  loop{if(low>=high){break;}let mid=(low+high)/2u;let x=keys[mid*2u];let y=keys[mid*2u+1u];
    if(x<a||(x==a&&y<b)){low=mid+1u;}else{high=mid;}}
  var found=0u;if(low<params.keys){if(keys[low*2u]==a&&keys[low*2u+1u]==b){found=1u;}}
  output[i]=found;
}`;
