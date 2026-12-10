export const VERBS = ["FRAME", "POINT", "COUPLE", "LINK", "JOIN", "FLIP", "HALT", "REPEAT"] as const;
export type Verb = typeof VERBS[number];
export type Status = "emerging" | "provisional" | "supported" | "contested" | "archived";
export type Polarity = "assert" | "negate" | "invert" | "suspend" | "neutral";
export interface Slot { name: string; roles: string[]; required: boolean; unit?: string }
export interface Rule { side: "left" | "right" | "inner" | "outer"; accepts: string[]; vetoes: string[] }
export interface Scope { kind: "span" | "block" | "clause" | "stream" | "local"; mode: "opens" | "closes" | "inside" | "bridges" | "unbounded"; tag?: string }
export interface Source { source: string; span: string; domain?: string }
export type Origin = "seed" | "gloss" | "usage" | "explicit";
export type Stage = "emerging" | "active" | "limited" | "contested" | "dormant" | "archived";
export interface Clause { id: string; verb: Verb; mode: string; slots: Slot[]; scope: Scope; polarity: Polarity; effect: string; attachments: Rule[]; conditions: string[]; evidence: Source[]; status: Status; confidence: number; exists?: boolean; limits?: { cannot: { assume: string[] } }; provenance?: { origin: Origin; source?: string; span?: string } }
export type Linkage = "full.intersection" | "partial.intersection" | "capability.trace" | "union" | "specialization" | "composition" | "conditional.substitution";
export interface Link {
  from: string;
  to: string;
  kind: Linkage;
  shared: string[];
  differences: string[];
  conditions: string[];
  strength: number;
}
export interface Expression {
  expression: string;
  clause: Clause;
  capabilities: string[];
  relations: string[];
  transformations: string[];
  conditions: string[];
  limits: { cannot: { assume: string[] } };
  overlap: Link[];
  composition: { "sub.profiles": string[] };
  provenance: { origin: Origin; source?: string; span?: string };
  lifecycle: { status: Stage; strength: number; utility: number; recency: number };
  quarantined: boolean;
}
export interface Part {
  part: string;
  selector: string;
  "sub.profile": string;
  expression: string;
  contribution: { count: number; contexts: number; added: string[]; gain: number };
}
export interface Lens { lens: string; clauses: string[]; expressions: string[]; notes?: string }
export interface Profile {
  unit: string; aliases: string[]; version: number; state: "seed" | "tentative" | "anchored" | "crystallized";
  envelope: { offers: string[]; demands: Record<string, string>; frame?: "opener" | "closer" | "self.contained" | "connector" | "modifier" | "unknown" };
  repertoire: Clause[]; expressions: Expression[]; attachments: Rule[]; parts: Part[]; lenses: Lens[];
  domains: Record<string, { status: "provisional" | "active" | "contested"; clauses: string[]; guards: string[] }>;
  merges: Array<{ target: string; kind: "partial.bridge" | "full.merge" | "conditional.link"; shared: string[]; notes: string[]; tag?: string }>;
}
export interface Entry { tier: "0A" | "0B"; aliases: string[]; clauses: Clause[] }
export interface Corpus { schema: number; source: { name: string; format: string }; entries: Record<string, Entry> }
export interface Event { kind: string; index: number; unit: string; neighbors: string[]; clause?: string; candidates?: string[]; selection?: "selected"|"provisional"; scopes?: string[]; trace?: string }

// Additive v0.2 records. The v0.1 runner continues to use Event unchanged.
export type Outcome = "confirmed" | "contradicted" | "held.out.hit" | "held.out.miss";
export interface Evidence extends Source {
  context: string;
  outcome: Outcome;
}
export interface Occurrence {
  occurrence: string;
  source: string;
  span: string;
  token: number;
  alias: string;
  window: { left: string[]; right: string[]; scopes: string[] };
  profile: string;
  roles: string[];
  status: "candidate" | "confirmed" | "contradicted" | "revised";
}
export interface Revision {
  revision: string;
  invalidated: [number, number];
  replayed: number;
  reason: string;
  replacement: string[];
}
export interface Checkpoint {
  checkpoint: string;
  source: string;
  span: string;
  token: number;
  scopes: string[];
  provisional: Record<string, string[]>;
  dependents: number[];
  total: number;
  length: number;
}
