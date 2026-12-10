import type { Profile, Revision } from "./types.js";
import { Run } from "./v02/identity.js";
import { norm } from "./profile.js";

/** An immutable record of a term that was unknown while a gloss was learned. */
export interface Demand {
  id: string;
  term: string;
  source: string;
  span: string;
  token: number;
  dependent: string;
  gloss: string;
  profile: string;
  "observed.at": number;
}
export interface Delta {
  id: string;
  demand: string;
  term: string;
  source: string;
  span: string;
  token: number;
  dependent: string;
  "resolved.profile": string;
  expressions: string[];
  revision: Revision;
}
export interface Ledger { demands: Demand[]; deltas: Delta[]; "next.demand": number; "next.delta": number }

/** Cross-document, append-only registry for gloss dependencies. */
export class Demands {
  readonly demands: Demand[] = [];
  readonly deltas: Delta[] = [];
  private demand = 1;
  private delta = 1;
  private readonly runs = new Map<string, Run>();

  add(input: Omit<Demand, "id" | "observed.at">): Demand {
    const item: Demand = { ...input, id: `dem.${String(this.demand++).padStart(6, "0")}`, "observed.at": Date.now() };
    this.demands.push(item);
    const key = scope(item.source, item.span);
    let run = this.runs.get(key);
    if (!run) { run = new Run(1); this.runs.set(key, run); }
    run.checkpoint(item.source, item.span, item.token, { scopes: ["gloss"], provisional: { [item.term]: [item.dependent] }, dependents: [item.token] });
    return structuredClone(item);
  }

  resolve(term: string, profile: Profile): Delta[] {
    const key = norm(term);
    const out: Delta[] = [];
    for (const demand of this.demands) {
      if (norm(demand.term) !== key || this.deltas.some(delta => delta.demand === demand.id && delta["resolved.profile"] === profile.unit)) continue;
      const run = this.runs.get(scope(demand.source, demand.span)) ?? new Run(1);
      this.runs.set(scope(demand.source, demand.span), run);
      const expressions = profile.expressions.map(expression => expression.expression);
      const revision = run.revise(demand.token, `Gloss dependency ${demand.term} resolved`, expressions, demand.source, demand.span);
      const delta: Delta = {
        id: `delta.${String(this.delta++).padStart(6, "0")}`, demand: demand.id, term: demand.term,
        source: demand.source, span: demand.span, token: demand.token, dependent: demand.dependent,
        "resolved.profile": profile.unit, expressions, revision
      };
      this.deltas.push(delta); out.push(structuredClone(delta));
    }
    return out;
  }

  pending(term?: string): Demand[] {
    return this.demands.filter(demand => (!term || norm(demand.term) === norm(term)) && !this.deltas.some(delta => delta.demand === demand.id));
  }
  serialize(): string {
    return JSON.stringify({ demands: this.demands, deltas: this.deltas, "next.demand": this.demand, "next.delta": this.delta } satisfies Ledger);
  }
  static restore(serialized: string): Demands {
    const data = JSON.parse(serialized) as Ledger;
    const registry = new Demands();
    registry.demands.push(...structuredClone(data.demands)); registry.deltas.push(...structuredClone(data.deltas));
    registry.demand = data["next.demand"]; registry.delta = data["next.delta"];
    for (const demand of registry.demands) {
      const key = scope(demand.source, demand.span);
      let run = registry.runs.get(key);
      if (!run) { run = new Run(1); registry.runs.set(key, run); }
      run.checkpoint(demand.source, demand.span, demand.token, { scopes: ["gloss"], provisional: { [demand.term]: [demand.dependent] }, dependents: [demand.token] });
    }
    return registry;
  }
}
function scope(source: string, span: string) { return `${source}\u0000${span}`; }
