import { canon } from "../profile.js";
import { Clause, Profile, Evidence } from "../types.js";

export interface Options {
  roles?: Record<string, string>;
  scopes?: Record<string, string>;
  effects?: Record<string, string>;
}
export interface Match {
  aligned: boolean;
  score: number;
  conflicts: string[];
  reconciliations: string[];
}
const family = (role: string, map: Record<string,string> = {}) => map[role] ?? ({
  left: "source", src: "source", source: "source", input: "source",
  right: "target", dst: "target", target: "target", output: "target",
  entity: "participant", referent: "participant", participant: "participant",
  action: "process", process: "process", operation: "process",
}[role] ?? role);
const map = (value:string,map:Record<string,string>={})=>map[value]??value;

/** Behavioral alignment is deliberately separate from canonical storage signs. */
export function align(a:Clause,b:Clause,options:Options={}):Match {
  const conflicts:string[]=[],reconciliations:string[]=[]; let score=0;
  if(a.verb!==b.verb){conflicts.push(`verb:${a.verb}/${b.verb}`);} else score+=2;
  if(a.mode!==b.mode){conflicts.push(`mode:${a.mode}/${b.mode}`);} else score+=1;
  if(a.polarity!==b.polarity){conflicts.push(`polarity:${a.polarity}/${b.polarity}`);} else score+=1;
  const effectA=map(a.effect,options.effects),effectB=map(b.effect,options.effects);
  if(effectA!==effectB) conflicts.push(`effect:${a.effect}/${b.effect}`); else {score+=2;if(a.effect!==b.effect)reconciliations.push(`effect:${a.effect}~${b.effect}`);}
  const scopeA=map(a.scope.tag??"",options.scopes),scopeB=map(b.scope.tag??"",options.scopes);
  if(a.scope.kind!==b.scope.kind||a.scope.mode!==b.scope.mode) conflicts.push(`"scope.shape":${a.scope.kind}/${a.scope.mode} vs ${b.scope.kind}/${b.scope.mode}`);
  else { score+=1; if(scopeA!==scopeB){score-=.5;reconciliations.push(`tag:${a.scope.tag??"∅"}~${b.scope.tag??"∅"}`);}else score+=.5; }
  const slotsA=slots(a,options.roles),slotsB=slots(b,options.roles);
  if(slotsA.length!==slotsB.length) conflicts.push("slot.arity");
  else {
    for(let i=0;i<slotsA.length;i++) {
      const x=slotsA[i],y=slotsB[i];
      if(x.required!==y.required) conflicts.push(`"slot.required":${x.name}/${y.name}`);
      if(x.label!==y.label) reconciliations.push(`slot.name:${x.label}~${y.label}`);
      const common=x.roles.filter(r=>y.roles.includes(r));
      if(x.roles.length&&y.roles.length&&!common.length) conflicts.push(`"slot.roles":${x.roles.join("|")}/${y.roles.join("|")}`);
      else {score+=1;if(x.name===y.name)score+=.25;}
    }
  }
  for(const x of a.attachments) for(const y of b.attachments) {
    if(x.side!==y.side) continue;
    const xr=x.accepts.map(r=>family(r,options.roles)), yr=y.accepts.map(r=>family(r,options.roles));
    if(xr.some(r=>y.vetoes.map(v=>family(v,options.roles)).includes(r))||yr.some(r=>x.vetoes.map(v=>family(v,options.roles)).includes(r))) conflicts.push(`"attachment.veto.conflict":${x.side}`);
  }
  return {aligned:conflicts.length===0,score,conflicts:[...new Set(conflicts)],reconciliations:[...new Set(reconciliations)]};
}
function slots(c:Clause,roles:Record<string,string>={}) {
  return c.slots.map(s=>({name:family(s.name,roles),label:s.name,roles:s.roles.map(r=>family(r,roles)).sort(),required:s.required}))
    .sort((a,b)=>a.name.localeCompare(b.name));
}
export function check(clause:Clause,observation:{side:"left"|"right";roles:string[];scopes?:string[]},options:Options={}) {
  const active=new Set(observation.scopes??[]),roles=new Set(observation.roles.map(r=>family(r,options.roles)));
  const veto=clause.attachments.find(a=>a.side===observation.side&&a.vetoes.some(v=>roles.has(family(v,options.roles))||active.has(v)));
  if(veto)return {compatible:false,reason:`veto:${veto.side}:${veto.vetoes.find(v=>roles.has(family(v,options.roles))||active.has(v))}`};
  const rule=clause.attachments.find(a=>a.side===observation.side);
  if(rule&&rule.accepts.length&&!rule.accepts.some(r=>r==="any"||roles.has(family(r,options.roles))||active.has(r))) return {compatible:false,reason:`unaccepted:${observation.side}`};
  return {compatible:true,reason:"accepted"};
}
function pair(a:string,b:string,ca:string,cb:string,kind:string) { return `${kind}:${[a,b].sort().join(":")}:${[ca,cb].sort().join(":")}`; }
function append(a:Profile,b:Profile,ca:Clause,cb:Clause,tag:string|undefined,kind:"partial.bridge"|"full.merge",id:string,alignment:Match) {
  for(const [target,source] of [[a,b],[b,a]] as const) {
    if(!target.repertoire.some(c=>c.id===id)) {
      const shared=structuredClone(ca); shared.id=id; shared.evidence=[...ca.evidence,...cb.evidence];
      shared.confidence=Math.min(1,(ca.confidence+cb.confidence)/2); target.repertoire.push(shared);
    }
    if(!target.merges.some(link=>link.target===source.unit&&link.kind===kind&&link.shared.includes(id))) {
      const link=target.merges.find(x=>x.target===source.unit&&x.kind===kind);
      if(link){link.shared.push(id);link.notes.push(...alignment.reconciliations.map(x=>`aligned ${x}`));}
      else target.merges.push({target:source.unit,kind,shared:[id],notes:alignment.reconciliations.map(x=>`aligned ${x}`),tag:tag});
    }
  }
}
export function bridge(a:Profile,b:Profile,tag?:string,options:Options={}) {
  const shared:string[]=[],notes:string[]=[],pairs:Array<[Clause,Clause,Match]> = [];
  for(const ca of a.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) for(const cb of b.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) {
    if(tag&&ca.scope.tag!==tag&&cb.scope.tag!==tag)continue;
    const alignment=align(ca,cb,options); if(alignment.aligned)pairs.push([ca,cb,alignment]);
  }
  for(const [ca,cb,alignment] of pairs) {
    const id=pair(a.unit,b.unit,ca.id,cb.id,"bridge");
    append(a,b,ca,cb,tag,"partial.bridge",id,alignment);shared.push(id);
  }
  if(!shared.length)notes.push("No behaviorally aligned clauses in the requested scope.");
  return {kind:"partial.bridge" as const,shared:[...new Set(shared)],notes};
}
export function merge(a:Profile,b:Profile,tag:string,options:Options={}) {
  const pairs:Array<[Clause,Clause,Match]>=[],reasons:string[]=[];
  for(const ca of a.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) for(const cb of b.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) {
    if(ca.verb!==cb.verb)continue;
    if(ca.scope.tag!==tag&&cb.scope.tag!==tag)continue;
    const alignment=align(ca,cb,options); if(alignment.aligned)pairs.push([ca,cb,alignment]);else reasons.push(...alignment.conflicts);
  }
  if(!pairs.length)reasons.push("No aligned core clauses in requested scope.");
  const candidates=new Set([...a.repertoire,...b.repertoire].filter(c=>c.scope.tag===tag).map(c=>c.id));
  const contradiction=[a,b].some(p=>Object.values(p.domains).some(f=>f.status==="contested"&&(f.clauses.length===0||f.clauses.some(id=>candidates.has(id)))));
  if(contradiction)reasons.push("Contested domain facet blocks full promotion.");
  if(reasons.length) return {...bridge(a,b,tag,options),reason:[...new Set(reasons)]};
  const shared:string[]=[];
  for(const [ca,cb,alignment] of pairs){const id=pair(a.unit,b.unit,ca.id,cb.id,"full");append(a,b,ca,cb,tag,"full.merge",id,alignment);shared.push(id);}
  return {kind:"full.merge" as const,shared:[...new Set(shared)]};
}

export function score(evidence:Evidence[]) {
  const contexts=new Set(evidence.map(e=>e.context)).size;
  const sources=new Set(evidence.map(e=>e.source)).size;
  const countContexts=(outcome:Evidence["outcome"])=>new Set(evidence.filter(e=>e.outcome===outcome).map(e=>e.context)).size;
  const confirmed=countContexts("confirmed");
  const contradicted=countContexts("contradicted");
  const hits=countContexts("held.out.hit");
  const misses=countContexts("held.out.miss");
  const total=hits+misses;
  const score=Math.max(0,Math.min(1,(Math.min(contexts,4)*.1)+(Math.min(sources,3)*.1)+(confirmed*.05)-(contradicted*.15)+(total?hits/total*.2:0)));
  return {score,contexts:contexts,sources:sources,confirmed,contradicted,hits:hits,misses:misses};
}
export function facet(profile:Profile,domain:string,ids:string[],evidence:Evidence[]) {
  const facet=profile.domains[domain]??{status:"provisional" as const,clauses:[],guards:[]};
  for(const id of ids)if(!facet.clauses.includes(id))facet.clauses.push(id);
  const summary=score(evidence);
  if(evidence.some(e=>e.outcome==="contradicted")){facet.status="contested";facet.guards.push("Contradictory contextual evidence; facet promotion withheld.");}
  else if(summary.contexts>=2&&summary.hits>0&&summary.misses===0)facet.status="active";
  else facet.status="provisional";
  profile.domains[domain]=facet;
  return {facet,summary};
}

export function signature(clause:Clause) {
  const c=canon(clause).clause;
  return JSON.stringify({verb:c.verb,mode:c.mode,polarity:c.polarity,effect:c.effect,slots:slots(c),scope:[c.scope.kind,c.scope.mode]});
}
