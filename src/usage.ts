import { add, wrap } from "./profile.js";
import { Executor } from "./compute.js";
import type { Clause, Expression, Stage, Occurrence, Outcome, Profile } from "./types.js";

export interface Component { clause: Clause; expression?: string; capabilities?: string[]; relations?: string[]; transformations?: string[]; }
export interface Sample {
  expression: string;
  occurrence: Occurrence;
  context: string;
  outcome: Outcome;
  behavior?: "compatible" | "distinct";
  restricted?: string[];
  "distinct.clause"?: Clause;
  "sub.profiles"?: Component[];
  "observed.at"?: number;
}
export interface Use extends Sample { "observed.at": number; }
export interface Summary {
  expression: string;
  strength: number;
  utility: number;
  prominence: number;
  "independent.support": number;
  contradictions: number;
}
export interface Policy { now?: number; "half.life"?: number; "dormant.after"?: number; "archive.negative"?: number; }
export interface Memo { records: Use[]; "next.sense": number; }
export type Transition = "observe" | "activate" | "expand" | "fork" | "limit" | "contest" | "dormant" | "archive" | "reactivate";
export interface Review { transition: Transition; expression: Expression; summary: Summary; status: Stage; fork?: Expression; "sub.profiles": Expression[]; }

/** Evaluates usage while retaining every expression and occurrence record. */
export class Usage {
  readonly records: Use[] = [];
  private sense = 1;
  constructor(checkpoint?: Memo, private gpu: Executor = new Executor()) {
    if (checkpoint) { this.records.push(...structuredClone(checkpoint.records)); this.sense = checkpoint["next.sense"]; }
  }

  async evaluate(owner: Profile, observation: Sample, options: Policy = {}): Promise<Review> {
    const original = owner.expressions.find(item => item.expression === observation.expression);
    if (!original) throw new Error(`Unknown expression: ${observation.expression}`);
    if (this.records.some(item => item.occurrence.occurrence === observation.occurrence.occurrence)) throw new Error(`Usage occurrence already evaluated: ${observation.occurrence.occurrence}`);
    const time = observation["observed.at"] ?? options.now ?? Date.now();
    if (!Number.isFinite(time) || time < 0) throw new Error("observed.at must be a finite nonnegative timestamp.");
    const record: Use = { ...structuredClone(observation), "observed.at": time };
    this.records.push(record);

    const fork = observation.behavior === "distinct" ? this.fork(owner, original, observation) : undefined;
    const added = observation.behavior === "compatible" ? this.accrete(owner, original, observation) : [];
    original.clause.evidence.push({ source: observation.occurrence.source, span: observation.occurrence.span, domain: "usage" });
    const summary = await this.summaryGpu(original.expression, time, options);
    original.clause.confidence = summary.strength;

    const before = original.lifecycle.status;
    let transition: Transition = "observe";
    if (before === "contested") {
      transition = "contest";
    } else if (observation.outcome === "contradicted" && observation.behavior === "distinct") {
      original.lifecycle.status = "contested"; transition = "contest";
    } else if (observation.restricted?.length) {
      original.lifecycle.status = "limited";
      for (const restriction of observation.restricted) if (!original.limits.cannot.assume.includes(restriction)) original.limits.cannot.assume.push(restriction);
      transition = "limit";
    } else if (summary.contradictions >= (options["archive.negative"] ?? 3) && summary.utility <= 0.1) {
      original.lifecycle.status = "archived"; transition = "archive";
    } else if (fork) {
      original.lifecycle.status = "active"; transition = "fork";
    } else if (summary["independent.support"] >= 2 && yes(observation.outcome)) {
      original.lifecycle.status = "active";
      transition = before === "dormant" || before === "archived" ? "reactivate" : before === "emerging" ? "activate" : fork ? "fork" : added.length ? "expand" : "observe";
    } else if (before === "dormant" || before === "archived") {
      if (yes(observation.outcome)) { original.lifecycle.status = "active"; transition = "reactivate"; }
    } else if (fork) {
      transition = "fork";
    } else if (added.length) {
      transition = "expand";
    }
    original.lifecycle.strength = summary.strength;
    original.lifecycle.utility = summary.utility;
    original.lifecycle.recency = time;
    return { transition, expression: structuredClone(original), summary, status: original.lifecycle.status, ...(fork ? { fork: structuredClone(fork) } : {}), "sub.profiles": added.map(item => structuredClone(item)) };
  }

  /** Applies disuse transitions without removing the expression. */
  async sweep(owner: Profile, now = Date.now(), options: Policy = {}): Promise<Summary[]> {
    const summaries: Summary[] = [];
    for (const expression of owner.expressions) {
      if (expression.lifecycle.status === "contested" || expression.lifecycle.status === "archived") continue;
      const summary = await this.summaryGpu(expression.expression, now, options), last = this.records.filter(item => item.expression === expression.expression).reduce((max, item) => Math.max(max, item["observed.at"]), 0);
      if (summary.prominence > 0 && now - last >= (options["dormant.after"] ?? 365 * 24 * 60 * 60 * 1000)) expression.lifecycle.status = "dormant";
      expression.lifecycle.strength = summary.strength; expression.lifecycle.utility = summary.utility; expression.lifecycle.recency = last;
      summaries.push(summary);
    }
    return summaries;
  }

  settle(owner: Profile, expression: string, status: "active" | "limited" | "dormant", reason: string): Expression {
    const item = owner.expressions.find(value => value.expression === expression);
    if (!item || item.lifecycle.status !== "contested") throw new Error("Expression is not contested.");
    if (!reason.trim()) throw new Error("A resolution reason is required.");
    item.lifecycle.status = status;
    item.clause.conditions.push(`Contestation resolved: ${reason.trim()}`);
    return structuredClone(item);
  }

  summary(expression: string, now = Date.now(), options: Policy = {}): Summary {
    const records = this.records.filter(item => item.expression === expression), half = options["half.life"] ?? 180 * 24 * 60 * 60 * 1000;
    if (!(half > 0)) throw new Error("half.life must be positive.");
    let positive = 0, negative = 0;
    for (const item of records) {
      const weight = Math.pow(0.5, Math.max(0, now - item["observed.at"]) / half);
      if (yes(item.outcome)) positive += weight; else negative += weight;
    }
    const distinct = new Set(records.filter(item => yes(item.outcome)).map(item => `${item.occurrence.source}\u0000${item.occurrence.span}`));
    const negatives = records.filter(item => !yes(item.outcome));
    const negs = new Set(negatives.map(item => `${item.occurrence.source}\u0000${item.occurrence.span}`));
    const strength = Math.max(0, Math.min(1, 0.15 + 0.12 * Math.min(distinct.size, 5) - 0.12 * Math.min(negs.size, 3)));
    const total = positive + negative;
    return { expression, strength, utility: total ? positive / total : 0, prominence: records.length, "independent.support": distinct.size, contradictions: negs.size };
  }

  async summaryGpu(expression: string, now = Date.now(), options: Policy = {}): Promise<Summary> {
    const records=this.records.filter(item=>item.expression===expression),half=options["half.life"]??180*24*60*60*1000;
    if(!(half>0))throw new Error("half.life must be positive.");
    const positive=new Set(records.filter(item=>yes(item.outcome)).map(item=>`${item.occurrence.source}\u0000${item.occurrence.span}`));
    const negative=new Set(records.filter(item=>!yes(item.outcome)).map(item=>`${item.occurrence.source}\u0000${item.occurrence.span}`));
    if(!records.length)return {expression,strength:.15,utility:0,prominence:0,"independent.support":0,contradictions:0};
    const data=new Float32Array(records.length*2);
    for(let index=0;index<records.length;index++){
      const item=records[index],weight=Math.pow(.5,Math.max(0,now-item["observed.at"])/half);
      data[index]=yes(item.outcome)?weight:0;data[records.length+index]=yes(item.outcome)?0:weight;
    }
    const sums=await this.gpu.sums(data,records.length),up=sums.values[0]??0,down=sums.values[1]??0,total=up+down;
    const strength=Math.max(0,Math.min(1,.15+.12*Math.min(positive.size,5)-.12*Math.min(negative.size,3)));
    const utility=total?up/total:0,expected=this.summary(expression,now,options);
    const tolerance=1e-6+2e-7*records.length;
    if(Math.abs(strength-expected.strength)>tolerance||Math.abs(utility-expected.utility)>tolerance||positive.size!==expected["independent.support"]||negative.size!==expected.contradictions||records.length!==expected.prominence)throw new Error(`GPU usage parity failed for ${expression}.`);
    return {expression,strength,utility,prominence:records.length,"independent.support":positive.size,contradictions:negative.size};
  }

  serialize(): string { return JSON.stringify({ records: this.records, "next.sense": this.sense } satisfies Memo); }
  static restore(serialized: string): Usage { return new Usage(JSON.parse(serialized) as Memo); }

  private fork(owner: Profile, original: Expression, observation: Sample): Expression | undefined {
    if (!observation["distinct.clause"]) throw new Error("A distinct usage requires distinct.clause.");
    const id = `usage.sense.${String(this.sense++).padStart(4, "0")}`;
    const clause = structuredClone(observation["distinct.clause"]); clause.id ||= `${id}.clause`;
    clause.evidence.push({ source: observation.occurrence.source, span: observation.occurrence.span, domain: "usage" });
    const sense = wrap(clause, { expression: id, provenance: { origin: "usage", source: observation.occurrence.source, span: observation.occurrence.span }, lifecycle: { status: "emerging" } });
    add(owner, sense);
    original.clause.conditions.push(`Distinct usage retained as ${id}`);
    return owner.expressions.find(item => item.expression === id);
  }

  private accrete(owner: Profile, parent: Expression, observation: Sample): Expression[] {
    const added: Expression[] = [];
    for (const item of observation["sub.profiles"] ?? []) {
      const id = item.expression ?? `usage.part.${String(this.sense++).padStart(4, "0")}`;
      const clause = structuredClone(item.clause); clause.id ||= `${id}.clause`;
      clause.evidence.push({ source: observation.occurrence.source, span: observation.occurrence.span, domain: "usage" });
      const child = add(owner, wrap(clause, { expression: id, capabilities: item.capabilities, relations: item.relations, transformations: item.transformations, provenance: { origin: "usage", source: observation.occurrence.source, span: observation.occurrence.span }, lifecycle: { status: "emerging" } }));
      parent.composition["sub.profiles"].push(child.expression);
      owner.parts.push({ part: child.expression, selector: "usage.sub.profiles", "sub.profile": child.expression, expression: parent.expression, contribution: { count: 1, contexts: 1, added: [observation.occurrence.window.scopes.join("/")], gain: 0 } });
      added.push(child);
    }
    return added;
  }
}

function yes(outcome: Outcome) { return outcome === "confirmed" || outcome === "held.out.hit"; }
