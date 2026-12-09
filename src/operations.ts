import { canon } from "./profile.js";
import { Clause, Profile } from "./types.js";

const signs=(p:Profile)=>new Map(p.repertoire.map(c=>[canon(c).signature,c]));
export function bridge(a:Profile,b:Profile,tag?:string) {
  const am=signs(a),bm=signs(b),shared:string[]=[],notes:string[]=[];
  for(const [sig,ca] of am) { const cb=bm.get(sig); if(cb) { const id=`bridge:${a.unit}:${b.unit}:${shared.length+1}`; const c=structuredClone(ca); c.id=id; c.evidence=[...ca.evidence,...cb.evidence]; c.confidence=Math.min(1,(ca.confidence+cb.confidence)/2); a.repertoire.push(c); b.repertoire.push(structuredClone(c)); shared.push(id); } }
  if (!shared.length) notes.push("No clauses had identical structural signs.");
  a.merges.push({target:b.unit,kind:"partial.bridge",shared:shared,notes:notes,tag:tag});
  b.merges.push({target:a.unit,kind:"partial.bridge",shared:shared,notes:notes,tag:tag});
  return {kind:"partial.bridge" as const,shared:shared,notes};
}
function compatibility(a:Clause,b:Clause,tag?:string):string[] {
  const reasons:string[]=[];
  const inScope=!tag||a.scope.tag===tag||b.scope.tag===tag;
  if(!inScope) reasons.push("Core clauses do not align in requested scope.");
  if(a.verb!==b.verb||a.mode!==b.mode||a.polarity!==b.polarity||a.effect!==b.effect) reasons.push("Core verb, mode, polarity, or effect differs.");
  const req=(c:Clause)=>c.slots.filter(s=>s.required).map(s=>`${s.name}:${[...s.roles].sort().join("|")}`).sort().join(",");
  if(req(a)!==req(b)) reasons.push("Required slots do not unify.");
  if(a.scope.kind!==b.scope.kind||a.scope.mode!==b.scope.mode) reasons.push("Scope rules collide.");
  for(const x of a.attachments) for(const y of b.attachments) if(x.side===y.side&&x.accepts.some(v=>y.vetoes.includes(v))||x.side===y.side&&y.accepts.some(v=>x.vetoes.includes(v))) reasons.push("Attachment vetoes contradict.");
  return reasons;
}
export function merge(a:Profile,b:Profile,tag:string) {
  const pairs:Array<[Clause,Clause]>=[]; const reasons:string[]=[];
  for(const ca of a.repertoire) for(const cb of b.repertoire) if(ca.verb===cb.verb&&ca.mode===cb.mode) { pairs.push([ca,cb]); reasons.push(...compatibility(ca,cb,tag)); }
  if(!pairs.length) reasons.push("No aligned core clauses found.");
  if(reasons.length) return {...bridge(a,b,tag),reason:[...new Set(reasons)]};
  const shared:string[]=[];
  for(const [ca,cb] of pairs) { const id=`merged:${a.unit}:${b.unit}:${shared.length+1}`; const merged=structuredClone(ca); merged.id=id; merged.evidence=[...ca.evidence,...cb.evidence]; a.repertoire.push(merged); b.repertoire.push(structuredClone(merged)); shared.push(id); }
  a.merges.push({target:b.unit,kind:"full.merge",shared:shared,notes:[],tag:tag});
  b.merges.push({target:a.unit,kind:"full.merge",shared:shared,notes:[],tag:tag});
  return {kind:"full.merge" as const,shared:shared};
}
export function split(input:{count:number;contexts:number;independent:boolean;base:number;score:number;threshold:number}) {
  const gain=input.score-input.base;
  return {split:input.count>=2&&input.contexts>=2&&input.independent&&gain>input.threshold,gain};
}
export function facet(p:Profile,domain:string,clauses:Clause[],contradiction=false) {
  const facet=p.domains[domain]??{status:"provisional" as const,clauses:[],guards:[]};
  for(const c of clauses) if(!facet.clauses.includes(c.id)) facet.clauses.push(c.id);
  if(contradiction) { facet.status="contested"; facet.guards.push("Contradictory observation recorded; baseline profile retained."); }
  else if(new Set(clauses.flatMap(c=>c.evidence.map(e=>e.span))).size>=2) facet.status="active";
  else facet.status="provisional";
  p.domains[domain]=facet;
  const spans=new Set(p.repertoire.flatMap(c=>c.evidence.map(e=>e.span))).size;
  if(p.state==="seed") p.state="tentative";
  if(spans>=2&&p.state==="tentative") p.state="anchored";
  return facet;
}
