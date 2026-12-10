import { Engine, type Learning } from "./runner.js";
import { norm } from "./profile.js";
import { Demands, type Delta } from "./resolve.js";
import type { Profile } from "./types.js";

export interface Gloss { term: string; gloss: string; source: string; span: string; id?: string }
export interface Acquisition extends Learning { input: Gloss; deltas: Delta[] }
export interface Failure { input: Gloss; attempts: number; error: string }
export interface Progress { completed: string[]; attempts: Record<string, number>; "dead.letters": Failure[]; checkpoints: number; pending: Gloss[]; }
export interface Snapshot { state: Progress; registry: string }
export interface Batch { "batch.size"?: number; retries?: number; "on.checkpoint"?: (checkpoint: Snapshot) => void | Promise<void> }

/** Scores glosses using current coverage and the registry's changing demand count. */
export function rank(inputs: Gloss[], engine: Engine, registry: Demands): Gloss[] {
  const remaining = [...inputs], ranked: Gloss[] = [];
  while (remaining.length) {
    const scored = remaining.map((input, index) => {
      const words = input.gloss.split(/\s+/).filter(Boolean), unique = [...new Set(words.map(norm))];
      const coverage = unique.length ? unique.filter(word => {
        const id = engine.aliases.get(word); const profile = id ? engine.profiles.get(id) : undefined;
        return !!profile?.repertoire.some(clause => !clause.effect.startsWith("adjacency."));
      }).length / unique.length : 0;
      const leverage = unique.reduce((sum, word) => sum + registry.pending(word).length, 0);
      return { input, index, score: coverage + leverage / Math.max(1, unique.length) };
    }).sort((a, b) => b.score - a.score || a.index - b.index);
    const chosen = scored[0].input; ranked.push(chosen); remaining.splice(remaining.indexOf(chosen), 1);
  }
  return ranked;
}

/** Runs gloss acquisition in bounded batches, preserving failures and resumable state. */
export class Acquire {
  readonly state: Progress = { completed: [], attempts: {}, "dead.letters": [], checkpoints: 0, pending: [] };
  constructor(readonly engine: Engine, readonly registry = new Demands()) {}

  async acquire(input: Gloss): Promise<Acquisition> {
    const before = new Map<string, number>();
    for (const profile of this.engine.profiles.values()) before.set(profile.unit, profile.expressions.length);
    const learned = await this.engine.learn(input.term, input.gloss, input.source, input.span);
    for (const event of learned.events) {
      if (event.kind !== "gloss.pending") continue;
      const unit = this.engine.profiles.get(event.unit), term = unit?.aliases[0] ?? event.unit;
      this.registry.add({ term, source: input.source, span: input.span, token: event.index, dependent: learned.profile.unit, gloss: input.gloss, profile: event.unit });
    }
    const deltas: Delta[] = [];
    for (const [unit, profile] of this.engine.profiles) {
      if (profile.expressions.length > (before.get(unit) ?? 0)) {
        for (const alias of profile.aliases) deltas.push(...this.registry.resolve(alias, profile));
      }
    }
    return { ...learned, input: structuredClone(input), deltas };
  }

  async process(inputs: Gloss[], options: Batch = {}): Promise<Acquisition[]> {
    const size = options["batch.size"] ?? 50, retries = options.retries ?? 2;
    if (!Number.isInteger(size) || size < 50 || size > 100) throw new Error("batch.size must be between 50 and 100");
    if (!Number.isInteger(retries) || retries < 0) throw new Error("retries must be a non-negative integer");
    const completed = new Set(this.state.completed), queued = new Set(this.state.pending.map(input => input.id ?? `${input.source}:${input.span}:${norm(input.term)}`));
    for (const input of inputs) {
      const id = input.id ?? `${input.source}:${input.span}:${norm(input.term)}`;
      if (!completed.has(id) && !queued.has(id)) { this.state.pending.push(structuredClone(input)); queued.add(id); }
    }
    const results: Acquisition[] = [];
    while (this.state.pending.length) {
      const count = Math.min(size, this.state.pending.length);
      for (let index = 0; index < count; index++) {
        const input = rank(this.state.pending, this.engine, this.registry)[0];
        const id = input.id ?? `${input.source}:${input.span}:${norm(input.term)}`;
        let succeeded = false, issue = "";
        for (let attempt = 0; attempt <= retries; attempt++) {
          this.state.attempts[id] = (this.state.attempts[id] ?? 0) + 1;
          try { results.push(await this.acquire(input)); this.state.completed.push(id); succeeded = true; break; }
          catch (error) { issue = error instanceof Error ? error.message : String(error); }
        }
        if (!succeeded) this.state["dead.letters"].push({ input: structuredClone(input), attempts: retries + 1, error: issue });
        this.state.pending = this.state.pending.filter(item => (item.id ?? `${item.source}:${item.span}:${norm(item.term)}`) !== id);
      }
      this.state.checkpoints++;
      await options["on.checkpoint"]?.(JSON.parse(this.checkpoint()) as Snapshot);
    }
    return results;
  }

  resume(options: Batch = {}): Promise<Acquisition[]> { return this.process([], options); }

  checkpoint(): string { return JSON.stringify({ state: this.state, registry: this.registry.serialize() } satisfies Snapshot); }
  static restore(engine: Engine, serialized: string): Acquire {
    const data = JSON.parse(serialized) as { state: Progress; registry: string };
    const acquirer = new Acquire(engine, Demands.restore(data.registry));
    Object.assign(acquirer.state, data.state);
    return acquirer;
  }
}

export function known(profile: Profile): number {
  return profile.repertoire.filter(clause => !clause.effect.startsWith("adjacency.")).length;
}
