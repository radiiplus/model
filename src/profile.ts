import { Clause, Linkage, Link, Expression, Origin, Stage, Polarity, Profile, Verb } from "./types.js";

const sorted = (xs: string[]) => [...xs].sort((a, b) => a.localeCompare(b));
export function norm(alias: string): string {
  const folded = alias.toLocaleLowerCase("en-US").replace(/[\u2018\u2019]/g, "'");
  if (/^'(?:s|d|m|re|ve|ll)$/.test(folded)) return folded;
  const trimmed = folded.replace(/^[\u201c\u201d\u2018'"([{]+|[.,!?;:\u2026\u201c\u201d\u2019'"')}\]]+$/g, "");
  return trimmed || `punct:${folded}`;
}
export function canon(clause: Clause): { clause: Clause; signature: string } {
  const c = structuredClone(clause);
  c.verb = c.verb.toUpperCase() as Verb; c.mode = c.mode.toLowerCase(); c.polarity = c.polarity.toLowerCase() as Polarity; c.effect = c.effect.toLowerCase();
  const ordered = (c.verb === "JOIN" && c.mode === "seq") || (c.verb === "LINK" && c.slots.some(s => s.name === "src")) ;
  c.slots = ordered ? c.slots.map(s => ({ ...s, roles: sorted(s.roles) })) : c.slots.map(s => ({ ...s, roles: sorted(s.roles) })).sort((a,b) => a.name.localeCompare(b.name));
  c.attachments = c.attachments.map(a => ({ ...a, accepts: sorted(a.accepts), vetoes: sorted(a.vetoes) })).sort((a,b) => a.side.localeCompare(b.side));
  c.conditions = sorted(c.conditions);
  const signature = JSON.stringify({ verb:c.verb, mode:c.mode, slots:c.slots.map(s=>[s.name,s.roles,s.required,s.unit??""]), attachments:c.attachments.map(a=>[a.side,a.accepts,a.vetoes]), conditions:c.conditions, limits:c.limits?.cannot.assume??[], scope:[c.scope.kind,c.scope.mode,c.scope.tag ?? ""], polarity:c.polarity, effect:c.effect, exists:c.exists===true });
  return { clause:c, signature };
}
export function make(input: Partial<Clause> & Pick<Clause,"verb"|"mode"|"effect">): Clause {
  const clause: Clause = { id: input.id ?? "", verb:input.verb, mode:input.mode, slots:input.slots ?? [], scope:input.scope ?? {kind:"local",mode:"inside"}, polarity:input.polarity ?? "neutral", effect:input.effect, attachments:input.attachments ?? [], conditions:input.conditions ?? [], evidence:input.evidence ?? [], status:input.status ?? "provisional", confidence:input.confidence ?? 0,...(input.exists===undefined?{}:{exists:input.exists}),...(input.limits?{limits:structuredClone(input.limits)}:{}),...(input.provenance?{provenance:structuredClone(input.provenance)}:{}) };
  return canon(clause).clause;
}
export interface Setup {
  expression?: string;
  capabilities?: string[];
  relations?: string[];
  transformations?: string[];
  conditions?: string[];
  limits?: { cannot?: { assume?: string[] } };
  composition?: { "sub.profiles"?: string[] };
  provenance?: { origin?: Origin; source?: string; span?: string };
  lifecycle?: Partial<{ status: Stage; strength: number; utility: number; recency: number }>;
}
export function wrap(clause:Clause,options:Setup={}):Expression {
  const origin=options.provenance?.origin??"usage",quarantined=origin==="explicit";
  return {
    expression:options.expression??clause.id,
    clause:structuredClone(clause),
    capabilities:[...(options.capabilities??[])],
    relations:[...(options.relations??[])],
    transformations:[...(options.transformations??[])],
    conditions:[...(options.conditions??clause.conditions)],
    limits:{cannot:{assume:[...(options.limits?.cannot?.assume??["unrestricted.substitution"])]}},
    overlap:[],
    composition:{"sub.profiles":[...(options.composition?.["sub.profiles"]??[])]},
    provenance:{origin,...(options.provenance?.source?{source:options.provenance.source}:{}),...(options.provenance?.span?{span:options.provenance.span}:{})},
    lifecycle:{status:quarantined?"dormant":options.lifecycle?.status??"emerging",strength:unit(options.lifecycle?.strength??0),utility:unit(options.lifecycle?.utility??0),recency:nonnegative(options.lifecycle?.recency??0)},
    quarantined,
  };
}
export function add(owner:Profile,item:Expression):Expression {
  if(owner.expressions.some(existing=>existing.expression===item.expression))throw new Error(`Expression already registered: ${item.expression}`);
  if(item.composition["sub.profiles"].includes(item.expression))throw new Error("An expression cannot contain itself as a sub profile.");
  for(const child of item.composition["sub.profiles"])if(!owner.expressions.some(existing=>existing.expression===child))throw new Error(`Unknown sub profile expression: ${child}`);
  if(item.overlap.some(link=>link.from!==item.expression))throw new Error("Expression overlap links must originate at their owning expression.");
  const stored=structuredClone(item);
  if(stored.provenance.origin==="explicit")stored.quarantined=true;
  if(stored.quarantined)stored.lifecycle.status="dormant";
  owner.expressions.push(stored);
  const name=stored.quarantined?"explicit.quarantine":"expressions";
  let lens=owner.lenses.find(value=>value.lens===name);
  if(!lens){lens={lens:name,clauses:[],expressions:[],...(stored.quarantined?{notes:"Explicit supplements remain quarantined."}:{})};owner.lenses.push(lens);}
  if(!lens.expressions.includes(stored.expression))lens.expressions.push(stored.expression);
  if(stored.clause.id&&!lens.clauses.includes(stored.clause.id))lens.clauses.push(stored.clause.id);
  for(const child of stored.composition["sub.profiles"])if(!owner.parts.some(part=>part.expression===stored.expression&&part["sub.profile"]===child))owner.parts.push({part:child,selector:"composition.sub.profiles","sub.profile":child,expression:stored.expression,contribution:{count:0,contexts:0,added:[],gain:0}});
  return stored;
}
export interface Terms { kind:Linkage; shared?:string[]; differences?:string[]; conditions?:string[]; strength:number }
export function correspond(left:Profile,from:Expression,right:Profile,to:Expression,options:Terms):Link {
  if(from.expression===to.expression)throw new Error("A correspondence must preserve distinct expression identities.");
  const source=left.expressions.find(item=>item.expression===from.expression),target=right.expressions.find(item=>item.expression===to.expression);
  if(!source||!target)throw new Error("Correspondence expressions must be registered with their owning profiles.");
  const link:Link={from:source.expression,to:target.expression,kind:options.kind,shared:[...(options.shared??[])],differences:[...(options.differences??[])],conditions:[...(options.conditions??[])],strength:unit(options.strength)};
  const prior=source.overlap.find(item=>item.to===link.to&&item.kind===link.kind);
  if(prior){if(JSON.stringify(prior)!==JSON.stringify(link))throw new Error("An existing directional correspondence cannot be overwritten.");return structuredClone(prior);}
  source.overlap.push(link);
  if(options.kind==="conditional.substitution") {
    const shared=`${link.from}->${link.to}`,note=[...link.conditions,...link.differences].join("; ")||"Conditional substitution correspondence.";
    let legacy=left.merges.find(item=>item.target===right.unit&&item.kind==="conditional.link");
    if(!legacy){legacy={target:right.unit,kind:"conditional.link",shared:[],notes:[]};left.merges.push(legacy);}
    if(!legacy.shared.includes(shared))legacy.shared.push(shared);
    if(!legacy.notes.includes(note))legacy.notes.push(note);
  }
  return structuredClone(link);
}
export function profile(unit: string, alias = ""): Profile {
  return { unit, aliases: alias ? [alias] : [], version:1, state:"seed", envelope:{offers:[],demands:{},frame:"unknown"}, repertoire:[],expressions:[],attachments:[],parts:[],lenses:[],domains:{},merges:[] };
}
export function encode(profile: Profile): string { return JSON.stringify(profile, null, 2); }
export function decode(json: string): Profile {
  const value=JSON.parse(json) as Partial<Profile>;
  value.expressions??=[];value.parts??=[];value.lenses??=[];
  for(const lens of value.lenses)lens.expressions??=[];
  return value as Profile;
}
export function trust(evidence: Clause["evidence"]): number {
  const spans = new Set(evidence.map(e=>e.span)).size, sources = new Set(evidence.map(e=>e.source)).size;
  return Math.min(1, 0.2 + Math.min(spans, 5) * 0.1 + Math.min(sources, 3) * 0.1);
}
function unit(value:number) {
  if(!Number.isFinite(value)||value<0||value>1)throw new Error("Strength and utility values must be between 0 and 1.");
  return value;
}
function nonnegative(value:number) {
  if(!Number.isFinite(value)||value<0)throw new Error("Recency must be a finite nonnegative number.");
  return value;
}
