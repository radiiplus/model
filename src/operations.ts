import { canon } from "./profile.js";
import { Clause, Profile } from "./types.js";
import { Executor } from "./compute.js";

const signs=(p:Profile)=>new Map([...p.repertoire].sort((a,b)=>a.id.localeCompare(b.id)).map(c=>[canon(c).signature,c]));
export function bridge(a:Profile,b:Profile,tag?:string) {
  const am=signs(a),bm=signs(b),shared:string[]=[],notes:string[]=[];
  for(const [sig,ca] of am) { const cb=bm.get(sig); if(cb) { const id=`bridge:${[a.unit,b.unit].sort().join(":")}:${sig}`; const c=structuredClone(ca); c.id=id; c.evidence=[...new Map([...ca.evidence,...cb.evidence].map(e=>[JSON.stringify(e),e])).entries()].sort(([x],[y])=>x.localeCompare(y)).map(([,e])=>e); c.confidence=Math.min(1,(ca.confidence+cb.confidence)/2); if(!a.repertoire.some(x=>x.id===id))a.repertoire.push(c); if(!b.repertoire.some(x=>x.id===id))b.repertoire.push(structuredClone(c)); shared.push(id); } }
  shared.sort();
  if (!shared.length) notes.push("No clauses had identical structural signs.");
  if(!a.merges.some(m=>m.target===b.unit&&m.kind==="partial.bridge"&&m.tag===tag))a.merges.push({target:b.unit,kind:"partial.bridge",shared:shared,notes:notes,tag:tag});
  if(!b.merges.some(m=>m.target===a.unit&&m.kind==="partial.bridge"&&m.tag===tag))b.merges.push({target:a.unit,kind:"partial.bridge",shared:shared,notes:notes,tag:tag});
  return {kind:"partial.bridge" as const,shared:shared,notes};
}
function compatibility(a:Clause,b:Clause,tag?:string):string[] {
  const reasons:string[]=[];
  const scope=!tag||(a.scope.tag===tag&&b.scope.tag===tag);
  if(!scope) reasons.push("Core clauses do not align in requested scope.");
  if(a.verb!==b.verb||a.mode!==b.mode||a.polarity!==b.polarity||a.effect!==b.effect) reasons.push("Core verb, mode, polarity, or effect differs.");
  const req=(c:Clause)=>c.slots.filter(s=>s.required).map(s=>`${s.name}:${[...s.roles].sort().join("|")}`).sort().join(",");
  if(req(a)!==req(b)) reasons.push("Required slots do not unify.");
  if(a.scope.kind!==b.scope.kind||a.scope.mode!==b.scope.mode) reasons.push("Scope rules collide.");
  for(const x of a.attachments) for(const y of b.attachments) if(x.side===y.side&&x.accepts.some(v=>y.vetoes.includes(v))||x.side===y.side&&y.accepts.some(v=>x.vetoes.includes(v))) reasons.push("Attachment vetoes contradict.");
  return reasons;
}
export function merge(a:Profile,b:Profile,tag:string) {
  const pairs:Array<[Clause,Clause]>=[]; const reasons:string[]=[];
  const scope=(c:Clause)=>!tag||c.scope.tag===tag;
  for(const ca of a.repertoire) if(scope(ca)) for(const cb of b.repertoire) if(scope(cb)&&ca.verb===cb.verb&&ca.mode===cb.mode) { pairs.push([ca,cb]); reasons.push(...compatibility(ca,cb,tag)); }
  if(!pairs.length) reasons.push("No aligned core clauses found.");
  if(reasons.length) return {...bridge(a,b,tag),reason:[...new Set(reasons)]};
  const shared:string[]=[];
  for(const [ca,cb] of pairs) { const id=`merged:${a.unit}:${b.unit}:${shared.length+1}`; const merged=structuredClone(ca); merged.id=id; merged.evidence=[...ca.evidence,...cb.evidence]; a.repertoire.push(merged); b.repertoire.push(structuredClone(merged)); shared.push(id); }
  a.merges.push({target:b.unit,kind:"full.merge",shared:shared,notes:[],tag:tag});
  b.merges.push({target:a.unit,kind:"full.merge",shared:shared,notes:[],tag:tag});
  return {kind:"full.merge" as const,shared:shared};
}

export const gpu = {
  async merge(a:Profile,b:Profile,tag:string,source?:Executor) {
    const device=source??new Executor();
    try{return await run(a,b,tag,device);}finally{if(!source)await device.close();}
  }
};

async function run(a:Profile,b:Profile,tag:string,device:Executor) {
  const scope=(c:Clause)=>!tag||c.scope.tag===tag,pairs:Array<[Clause,Clause]>=[];
  for(const left of a.repertoire)if(scope(left))for(const right of b.repertoire)if(scope(right)&&left.verb===right.verb&&left.mode===right.mode)pairs.push([left,right]);
  if(!pairs.length)return {...bridge(a,b,tag),backend:"cpu" as const,parity:true,reason:["No aligned core clauses found."]};
  const width=4,matrix=new Float32Array(pairs.length*width),notes=pairs.map(([left,right])=>compatibility(left,right,tag));
  for(let row=0;row<pairs.length;row++){
    const [left,right]=pairs[row],offset=row*width;
    matrix[offset]=left.verb===right.verb&&left.mode===right.mode&&left.polarity===right.polarity&&left.effect===right.effect?1:0;
    matrix[offset+1]=need(left)===need(right)?1:0;
    matrix[offset+2]=left.scope.kind===right.scope.kind&&left.scope.mode===right.scope.mode?1:0;
    matrix[offset+3]=!clash(left,right)?1:0;
  }
  const sums=await device.sums(matrix,width),ok=pairs.map((_,row)=>sums.values[row]===width);
  for(let row=0;row<pairs.length;row++)if(ok[row]!== (notes[row].length===0))throw new Error(`GPU merge parity failed for pair ${row}.`);
  const reasons=[...new Set(notes.flat())];
  if(reasons.length)return {...bridge(a,b,tag),reason:reasons,backend:sums.backend,parity:true};
  const shared:string[]=[];
  for(const [left,right] of pairs){const id=`merged:${a.unit}:${b.unit}:${shared.length+1}`,item=structuredClone(left);item.id=id;item.evidence=[...left.evidence,...right.evidence];a.repertoire.push(item);b.repertoire.push(structuredClone(item));shared.push(id);}
  a.merges.push({target:b.unit,kind:"full.merge",shared,notes:[],tag});
  b.merges.push({target:a.unit,kind:"full.merge",shared,notes:[],tag});
  return {kind:"full.merge" as const,shared,backend:sums.backend,parity:true};
}

function need(c:Clause){return c.slots.filter(slot=>slot.required).map(slot=>`${slot.name}:${[...slot.roles].sort().join("|")}`).sort().join(",");}
function clash(a:Clause,b:Clause){return a.attachments.some(left=>b.attachments.some(right=>left.side===right.side&&(left.accepts.some(item=>right.vetoes.includes(item))||right.accepts.some(item=>left.vetoes.includes(item)))));}
export function split(input:{count:number;contexts:number;independent:boolean;base:number;score:number;threshold:number}) {
  const gain=input.score-input.base;
  return {split:input.count>=2&&input.contexts>=2&&input.independent&&gain>input.threshold,gain};
}
export function facet(p:Profile,domain:string,clauses:Clause[],contradiction=false) {
  const facet=p.domains[domain]??{status:"provisional" as const,clauses:[],guards:[]};
  for(const c of clauses) if(!facet.clauses.includes(c.id)) facet.clauses.push(c.id);
  if(contradiction) {
    facet.status="contested";
    const guard="Contradictory observation recorded; explicit resolution required.";
    if(!facet.guards.includes(guard)) facet.guards.push(guard);
  } else if(facet.status!=="contested") {
    facet.status=new Set(clauses.flatMap(c=>c.evidence.map(e=>e.span))).size>=2?"active":"provisional";
  }
  p.domains[domain]=facet;
  const spans=new Set([...p.repertoire,...clauses].flatMap(c=>c.evidence.map(e=>e.span))).size;
  if(contradiction||Object.values(p.domains).some(item=>item.status==="contested")) p.state="tentative";
  else {
    if(p.state==="seed") p.state="tentative";
    if(spans>=2&&p.state==="tentative") p.state="anchored";
  }
  return facet;
}

export function settle(p:Profile,domain:string,status:"provisional"|"active",reason:string) {
  const facet=p.domains[domain];
  if(!facet||facet.status!=="contested") throw new Error(`Facet ${domain} is not contested.`);
  const note=reason.trim();
  if(!note) throw new Error("A resolution reason is required.");
  facet.status=status;
  facet.guards.push(`Explicit resolution to ${status}: ${note}`);
  return facet;
}
