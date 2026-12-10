import { canon } from "../profile.js";
import { Clause, Profile, Evidence } from "../types.js";
import { Executor } from "../compute.js";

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
  const first=map(a.effect,options.effects),second=map(b.effect,options.effects);
  if(first!==second) conflicts.push(`effect:${a.effect}/${b.effect}`); else {score+=2;if(a.effect!==b.effect)reconciliations.push(`effect:${a.effect}~${b.effect}`);}
  const one=map(a.scope.tag??"",options.scopes),two=map(b.scope.tag??"",options.scopes);
  if(a.scope.kind!==b.scope.kind||a.scope.mode!==b.scope.mode) conflicts.push(`"scope.shape":${a.scope.kind}/${a.scope.mode} vs ${b.scope.kind}/${b.scope.mode}`);
  else { score+=1; if(one!==two){score-=.5;reconciliations.push(`tag:${a.scope.tag??"∅"}~${b.scope.tag??"∅"}`);}else score+=.5; }
  const left=slots(a,options.roles),right=slots(b,options.roles);
  if(left.length!==right.length) conflicts.push("slot.arity");
  else {
    for(let i=0;i<left.length;i++) {
      const x=left[i],y=right[i];
      if(x.required!==y.required) conflicts.push(`"slot.required":${x.name}/${y.name}`);
      if(x.label!==y.label) reconciliations.push(`slot.name:${x.label}~${y.label}`);
      const common=x.roles.filter(r=>y.roles.includes(r));
      if(x.roles.length&&y.roles.length&&!common.length) conflicts.push(`"slot.roles":${x.roles.join("|")}/${y.roles.join("|")}`);
      else {score+=1;if(x.name===y.name)score+=.25;}
    }
  }
  for(const x of a.attachments) for(const y of b.attachments) {
    if(x.side!==y.side) continue;
    const accept=x.accepts.map(r=>family(r,options.roles)), allow=y.accepts.map(r=>family(r,options.roles));
    if(accept.some(r=>y.vetoes.map(v=>family(v,options.roles)).includes(r))||allow.some(r=>x.vetoes.map(v=>family(v,options.roles)).includes(r))) conflicts.push(`"attachment.veto.conflict":${x.side}`);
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
function pair(one:string,two:string,left:string,right:string,kind:string) { return `${kind}:${[one,two].sort().join(":")}:${[left,right].sort().join(":")}`; }
function append(a:Profile,b:Profile,left:Clause,right:Clause,tag:string|undefined,kind:"partial.bridge"|"full.merge",id:string,alignment:Match) {
  for(const [target,source] of [[a,b],[b,a]] as const) {
    if(!target.repertoire.some(c=>c.id===id)) {
      const shared=structuredClone(left); shared.id=id; shared.evidence=[...left.evidence,...right.evidence];
      shared.confidence=Math.min(1,(left.confidence+right.confidence)/2); target.repertoire.push(shared);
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
  for(const left of a.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) for(const right of b.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) {
    if(tag&&left.scope.tag!==tag&&right.scope.tag!==tag)continue;
    const alignment=align(left,right,options); if(alignment.aligned)pairs.push([left,right,alignment]);
  }
  for(const [left,right,alignment] of pairs) {
    const id=pair(a.unit,b.unit,left.id,right.id,"bridge");
    append(a,b,left,right,tag,"partial.bridge",id,alignment);shared.push(id);
  }
  if(!shared.length)notes.push("No behaviorally aligned clauses in the requested scope.");
  return {kind:"partial.bridge" as const,shared:[...new Set(shared)],notes};
}
export function merge(a:Profile,b:Profile,tag:string,options:Options={}) {
  const pairs:Array<[Clause,Clause,Match]>=[],reasons:string[]=[];
  for(const left of a.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) for(const right of b.repertoire.filter(c=>!c.id.startsWith("bridge:")&&!c.id.startsWith("full:"))) {
    if(left.verb!==right.verb)continue;
    if(left.scope.tag!==tag||right.scope.tag!==tag)continue;
    const alignment=align(left,right,options); if(alignment.aligned)pairs.push([left,right,alignment]);else reasons.push(...alignment.conflicts);
  }
  if(!pairs.length)reasons.push("No aligned core clauses in requested scope.");
  const candidates=new Set([...a.repertoire,...b.repertoire].filter(c=>c.scope.tag===tag).map(c=>c.id));
  const contradiction=[a,b].some(p=>Object.values(p.domains).some(f=>f.status==="contested"&&(f.clauses.length===0||f.clauses.some(id=>candidates.has(id)))));
  if(contradiction)reasons.push("Contested domain facet blocks full promotion.");
  if(reasons.length) return {...bridge(a,b,tag,options),reason:[...new Set(reasons)]};
  const shared:string[]=[];
  for(const [left,right,alignment] of pairs){const id=pair(a.unit,b.unit,left.id,right.id,"full");append(a,b,left,right,tag,"full.merge",id,alignment);shared.push(id);}
  return {kind:"full.merge" as const,shared:[...new Set(shared)]};
}

export const gpu = {
  async merge(a:Profile,b:Profile,tag:string,options:Options={},source?:Executor) {
    const device=source??new Executor();
    try{return await run(a,b,tag,options,device);}finally{if(!source)await device.close();}
  }
};

async function run(a:Profile,b:Profile,tag:string,options:Options,device:Executor) {
  const pairs:Array<[Clause,Clause,Match]>=[],reasons:string[]=[];
  for(const left of a.repertoire.filter(item=>!item.id.startsWith("bridge:")&&!item.id.startsWith("full:")))for(const right of b.repertoire.filter(item=>!item.id.startsWith("bridge:")&&!item.id.startsWith("full:"))){
    if(left.verb!==right.verb||left.scope.tag!==tag||right.scope.tag!==tag)continue;
    const result=align(left,right,options);pairs.push([left,right,result]);if(!result.aligned)reasons.push(...result.conflicts);
  }
  const matrix=new Float32Array(pairs.map(([, , result])=>result.aligned?1:0));
  if(pairs.length){
    const sums=await device.sums(matrix,1);
    for(let row=0;row<pairs.length;row++)if((sums.values[row]===1)!==pairs[row][2].aligned)throw new Error(`GPU behavioral merge parity failed for pair ${row}.`);
    if(sums.values.some(value=>value!==1))reasons.push(...pairs.flatMap(([, , result])=>result.conflicts));
    const blocked=new Set([...a.repertoire,...b.repertoire].filter(item=>item.scope.tag===tag).map(item=>item.id));
    if([a,b].some(item=>Object.values(item.domains).some(facet=>facet.status==="contested"&&(facet.clauses.length===0||facet.clauses.some(id=>blocked.has(id))))))reasons.push("Contested domain facet blocks full promotion.");
    if(!reasons.length){
      const shared:string[]=[];
      for(const [left,right,result] of pairs){const id=pair(a.unit,b.unit,left.id,right.id,"full");append(a,b,left,right,tag,"full.merge",id,result);shared.push(id);}
      return {kind:"full.merge" as const,shared:[...new Set(shared)],backend:sums.backend,parity:true};
    }
    const bridged=bridge(a,b,tag,options);
    return {...bridged,reason:[...new Set(reasons)],backend:sums.backend,parity:true};
  }
  reasons.push("No aligned core clauses in requested scope.");
  return {...bridge(a,b,tag,options),reason:[...new Set(reasons)],backend:"cpu" as const,parity:true};
}

export function score(evidence:Evidence[]) {
  const contexts=new Set(evidence.map(e=>e.context)).size;
  const sources=new Set(evidence.map(e=>e.source)).size;
  const count=(outcome:Evidence["outcome"])=>new Set(evidence.filter(e=>e.outcome===outcome).map(e=>e.context)).size;
  const confirmed=count("confirmed");
  const contradicted=count("contradicted");
  const hits=count("held.out.hit");
  const misses=count("held.out.miss");
  const total=hits+misses;
  const score=Math.max(0,Math.min(1,(Math.min(contexts,4)*.1)+(Math.min(sources,3)*.1)+(confirmed*.05)-(contradicted*.15)+(total?hits/total*.2:0)));
  return {score,contexts:contexts,sources:sources,confirmed,contradicted,hits:hits,misses:misses};
}
export function facet(profile:Profile,domain:string,ids:string[],evidence:Evidence[]) {
  const facet=profile.domains[domain]??{status:"provisional" as const,clauses:[],guards:[]};
  for(const id of ids)if(!facet.clauses.includes(id))facet.clauses.push(id);
  const summary=score(evidence);
  if(evidence.some(e=>e.outcome==="contradicted")){
    facet.status="contested";
    const guard="Contradictory contextual evidence; explicit resolution required.";
    if(!facet.guards.includes(guard))facet.guards.push(guard);
  } else if(facet.status!=="contested") {
    facet.status=summary.contexts>=2&&summary.hits>0&&summary.misses===0?"active":"provisional";
  }
  profile.domains[domain]=facet;
  const contested=Object.values(profile.domains).some(item=>item.status==="contested");
  const spans=new Set(evidence.map(item=>item.span)).size;
  if(contested||evidence.some(item=>item.outcome==="contradicted"))profile.state="tentative";
  else {
    if(profile.state==="seed")profile.state="tentative";
    if(spans>=2&&profile.state==="tentative")profile.state="anchored";
  }
  return {facet,summary};
}

export function settle(profile:Profile,domain:string,status:"provisional"|"active",reason:string) {
  const facet=profile.domains[domain];
  if(!facet||facet.status!=="contested")throw new Error(`Facet ${domain} is not contested.`);
  const note=reason.trim();
  if(!note)throw new Error("A resolution reason is required.");
  facet.status=status;
  facet.guards.push(`Explicit resolution to ${status}: ${note}`);
  return facet;
}

export function signature(clause:Clause) {
  const c=canon(clause).clause;
  return JSON.stringify({verb:c.verb,mode:c.mode,polarity:c.polarity,effect:c.effect,slots:slots(c),scope:[c.scope.kind,c.scope.mode]});
}
