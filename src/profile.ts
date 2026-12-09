import { Clause, Polarity, Scope, Profile, Verb } from "./types.js";

const sorted = (xs: string[]) => [...xs].sort((a, b) => a.localeCompare(b));
export function canon(clause: Clause): { clause: Clause; signature: string } {
  const c = structuredClone(clause);
  c.verb = c.verb.toUpperCase() as Verb; c.mode = c.mode.toLowerCase(); c.polarity = c.polarity.toLowerCase() as Polarity; c.effect = c.effect.toLowerCase();
  const ordered = (c.verb === "JOIN" && c.mode === "seq") || (c.verb === "LINK" && c.slots.some(s => s.name === "src")) ;
  c.slots = ordered ? c.slots.map(s => ({ ...s, roles: sorted(s.roles) })) : c.slots.map(s => ({ ...s, roles: sorted(s.roles) })).sort((a,b) => a.name.localeCompare(b.name));
  c.attachments = c.attachments.map(a => ({ ...a, accepts: sorted(a.accepts), vetoes: sorted(a.vetoes) })).sort((a,b) => a.side.localeCompare(b.side));
  c.conditions = sorted(c.conditions);
  const signature = JSON.stringify({ verb:c.verb, mode:c.mode, slots:c.slots.map(s=>[s.name,s.roles,s.required]), scope:[c.scope.kind,c.scope.mode,c.scope.tag ?? ""], polarity:c.polarity, effect:c.effect });
  return { clause:c, signature };
}
export function make(input: Partial<Clause> & Pick<Clause,"verb"|"mode"|"effect">): Clause {
  const clause: Clause = { id: input.id ?? "", verb:input.verb, mode:input.mode, slots:input.slots ?? [], scope:input.scope ?? {kind:"local",mode:"inside"}, polarity:input.polarity ?? "neutral", effect:input.effect, attachments:input.attachments ?? [], conditions:input.conditions ?? [], evidence:input.evidence ?? [], status:input.status ?? "provisional", confidence:input.confidence ?? 0 };
  return canon(clause).clause;
}
export function profile(unit: string, alias = ""): Profile {
  return { unit, aliases: alias ? [alias] : [], version:1, state:"seed", envelope:{offers:[],demands:{},frame:"unknown"}, repertoire:[],attachments:[],parts:[],lenses:[],domains:{},merges:[] };
}
export function encode(profile: Profile): string { return JSON.stringify(profile, null, 2); }
export function decode(json: string): Profile { return JSON.parse(json) as Profile; }
export function trust(evidence: Clause["evidence"]): number {
  const spans = new Set(evidence.map(e=>e.span)).size, sources = new Set(evidence.map(e=>e.source)).size;
  return Math.min(1, 0.2 + Math.min(spans, 5) * 0.1 + Math.min(sources, 3) * 0.1);
}
