import { readFile } from "node:fs/promises";
import { profile, make, trust } from "./profile.js";
import { Clause, Event, Corpus, Profile, Verb } from "./types.js";

type Seed = Record<string, Record<string,string>>;
export interface Neighbor { unit:string; alias:string; roles:string[]; frame?:string; open?:string; potential?:string[]; pending?:boolean; boundary?:boolean }
export interface Context { left?:Neighbor; before?:Neighbor; right?:Neighbor; after?:Neighbor; scopes:string[] }
export interface Evaluation { id:string; score:number; matched:string[]; veto?:string }
export interface Step { unit:string; selected?:string; deferred:boolean; provisional?:boolean; candidates:Evaluation[] }
export const MARGIN=1;
function norm(alias:string) {
  return alias.toLowerCase().replace(/^[“”‘’"([{]+/,"").replace(/[.,!?;:…“”‘’"')}\]]+$/,"");
}
function valid(seed: Seed | Corpus): seed is Corpus { return typeof (seed as Corpus).schema === "number" && !!(seed as Corpus).entries; }
export class Engine {
  readonly profiles = new Map<string, Profile>();
  readonly aliases = new Map<string,string>();
  readonly last:Step[]=[];
  private readonly scopes=new Map<string,string[]>();
  private nextId = 1;
  constructor(private seed: Seed | Corpus) {
    if (valid(seed)) {
      for (const [key, entry] of Object.entries(seed.entries)) {
        const p=this.get(key); p.aliases=[...new Set([...p.aliases,...entry.aliases])]; p.state="seed";
        p.repertoire.push(...structuredClone(entry.clauses));
        p.envelope.offers.push(...new Set(entry.clauses.map(c=>c.verb.toLowerCase())));
        p.attachments.push(...entry.clauses.flatMap(c=>c.attachments));
        if(entry.clauses.some(c=>c.verb==="FRAME"&&c.scope.mode==="opens")) p.envelope.frame="opener";
        else if(entry.clauses.some(c=>c.verb==="POINT")) p.envelope.frame="self.contained";
      }
      return;
    }
    for (const [verb, items] of Object.entries(seed)) for (const [alias,mode] of Object.entries(items)) {
      const p = this.get(alias); p.state = "seed";
      const frame = verb === "FRAME";
      const clause = make({id:`${p.unit}:c1`,verb:verb as Verb,mode,effect: this.effect(verb,mode),polarity:verb === "FLIP" ? "negate" : "neutral",scope:{kind:frame?"span":"local",mode:frame?"opens":"inside",tag:frame?"referent.span":undefined},slots: verb === "COUPLE" ? [{name:"left",roles:["participant"],required:true},{name:"right",roles:["state","participant"],required:true}] : [],status:"supported",confidence:0.25});
      p.repertoire.push(clause); p.attachments.push(...clause.attachments); p.envelope.offers.push(verb.toLowerCase());
      if (frame) p.envelope.frame="opener";
    }
  }
  static async load(path = new URL("../fixtures/data.json", import.meta.url)) {
    const bundle=JSON.parse(await readFile(path,"utf8")) as {base:{seed:Seed|Corpus}};
    return new Engine(bundle.base.seed);
  }
  get(alias: string): Profile {
    const normalized=norm(alias); const prior = this.aliases.get(normalized);
    if (prior) { const p=this.profiles.get(prior)!; if(!p.aliases.includes(alias))p.aliases.push(alias);return p; }
    const id=`u.${String(this.nextId++).padStart(4,"0")}`, p=profile(id,alias); this.profiles.set(id,p); this.aliases.set(normalized,id); return p;
  }
  ingest(input: string | string[], source="stream", span=`span.${Date.now()}`, domain?:string): Event[] {
    const tokens = Array.isArray(input) ? input : input.trim().split(/\s+/).filter(Boolean);
    const units=tokens.map(t=>this.get(t)), events:Event[]=[];
    this.last.length=0;
    const active=this.scopes.get(source)??[];
    const opens=new Map<number,string>();
    const chosen=new Map<number,string>(),pending:number[]=[];
    for(let i=0;i<units.length;i++) {
      const p=units[i];
      const evidence={source,span,domain}; const known=p.repertoire;
      if (!known.length) {
        const left=units[i-1],right=units[i+1]; const role = inferredRole(left,right,i,units,active);
        p.state="tentative"; p.envelope.frame=role === "modifier" ? "modifier" : role === "entity" ? "self.contained" : "unknown";
        p.envelope.offers.push(role); const c=make({id:`${p.unit}:c${p.version}`,verb:"LINK",mode:"observed",effect:`adjacency.${role}`,slots:[{name:"left",roles:left?["any"]:[],required:!!left},{name:"right",roles:right?["any"]:[],required:!!right}],scope:{kind:"local",mode:"inside"},polarity:"neutral",evidence:[evidence],confidence:trust([evidence])}); p.repertoire.push(c);
      }
      const context=buildContext(units,i,active,opens,chosen,tokens);
      const step=choose(p,context,MARGIN); this.last.push(step);
      const peers=[context.left,context.right].filter((x):x is Neighbor=>!!x);
      const evaluated=step.candidates;
      if(step.deferred) {
        pending.push(i); const kind="ambiguous.defer";
        events.push({kind,index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),candidates:evaluated.filter(c=>!c.veto).map(c=>c.id),selection:"provisional",trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)} [${c.matched.join(", ")}]`}`).join("; ")||"No clause passed hard gates."});
        continue;
      }
      if(step.provisional) { events.push({kind:"provisional.split",index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),candidates:evaluated.filter(c=>!c.veto).map(c=>c.id),selection:"provisional",trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)} [${c.matched.join(", ")}]`}`).join("; ")});continue; }
      const selected=p.repertoire.find(c=>c.id===step.selected);
      if(!selected) {
        events.push({kind:"veto.hit",index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)}`}`).join("; ")||"No clauses in repertoire."});
        continue;
      }
      selected.evidence.push(evidence); selected.confidence=trust(selected.evidence);
      chosen.set(i,selected.id);
      const structuralEvent:Event={kind:selected.status==="provisional"?"clause.provisional":this.eventKind(selected.verb),index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),clause:selected.id,candidates:[selected.id],selection:selected.status==="provisional"?"provisional":"selected",trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)} [${c.matched.join(", ")}]`}`).join("; ")}; events.push(structuralEvent);
      for(const slot of selected.slots.filter(s=>s.required)) {
        const neighbor=slotNeighbor(slot.name,i,units); if(!neighbor) continue;
        const roles=rolesAt(neighbor,units.indexOf(neighbor),units); const satisfied=slot.roles.includes("any")||slot.roles.some(r=>roles.has(r));
        if(satisfied) {
          events.push({kind:"satisfies.demand",index:i,unit:neighbor.unit,neighbors:[p.unit],clause:selected.id,trace:`slot ${slot.name}`});
          if(!neighbor.repertoire.some(c=>!c.effect.startsWith("adjacency."))) { const role=slot.roles.find(r=>r!=="any"&&roles.has(r)); if(role&&!neighbor.envelope.offers.includes(role)){neighbor.envelope.offers.push(role);events.push({kind:"provisional.role",index:i,unit:neighbor.unit,neighbors:[p.unit],clause:selected.id,trace:`role ${role} inferred from slot ${slot.name}`});} }
        }
        else if(!neighbor.repertoire.some(c=>!c.effect.startsWith("adjacency."))) { const offered=slot.roles.find(r=>r!=="any"); if(offered){neighbor.envelope.offers.push(offered);neighbor.envelope.demands[`"expected.by":${p.unit}`]=offered;events.push({kind:"provisional.role",index:i,unit:neighbor.unit,neighbors:[p.unit],clause:selected.id,trace:`provisional role ${offered} from slot ${slot.name}`});} }
      }
      if((selected.scope.mode==="opens"&&selected.verb==="FRAME"||selected.verb==="LINK"&&selected.mode==="depend")&&selected.scope.tag) { active.push(selected.scope.tag);opens.set(i,selected.scope.tag);structuralEvent.scopes=[...active]; }
      else structuralEvent.scopes=[...active];
      if(selected.scope.mode==="closes") {
        const tag=selected.scope.tag; const scopeIndex=tag?active.lastIndexOf(tag):-1;
        if(scopeIndex>=0) active.splice(scopeIndex,1);
      }
      if(!known.some(c=>!c.effect.startsWith("adjacency."))) {
        const inferred=rolesAt(p,i,units);
        for(const role of ["referent.head","process","bounded.entity"]) if(inferred.has(role)&&!p.envelope.offers.includes(role)) p.envelope.offers.push(role);
        if(inferred.has("referent.head")) p.envelope.frame="self.contained";
        if(inferred.has("referent.head")&&active.includes("referent.span")&&units[i+1]?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="depend")) {
          const scopeIndex=active.lastIndexOf("referent.span"); if(scopeIndex>=0){active.splice(scopeIndex,1);events.push({kind:"closes.frame",index:i,unit:p.unit,neighbors:[units[i-1]?.unit,units[i+1]?.unit].filter(Boolean) as string[],scopes:[...active],trace:"referent head filled; dependent clause link begins at next unit"});}
        }
      }
      for(let j=pending.length-1;j>=0;j--) {
        const step=pending[j]; if(step>=i) continue;
        const prior=units[step],context=buildContext(units,step,active,opens,chosen,tokens),recheck=choose(prior,context,MARGIN);
        if(recheck.deferred) continue;
        this.last[step]=recheck; pending.splice(j,1);
        const branch=prior.repertoire.find(c=>c.id===recheck.selected);
        if(branch&&!recheck.provisional) {
          branch.evidence.push({source,span,domain});branch.confidence=trust(branch.evidence);chosen.set(step,branch.id);
          if((branch.scope.mode==="opens"&&branch.verb==="FRAME"||branch.verb==="LINK"&&branch.mode==="depend")&&branch.scope.tag){active.push(branch.scope.tag);opens.set(step,branch.scope.tag);}
          events.push({kind:"deferred.resolved",index:step,unit:prior.unit,neighbors:[context.left?.unit,context.right?.unit].filter(Boolean) as string[],clause:branch.id,candidates:[branch.id],selection:"selected",scopes:[...active],trace:`re-evaluated after token ${i} resolved its structural role`});
        } else events.push({kind:"deferred.provisional",index:step,unit:prior.unit,neighbors:[context.left?.unit,context.right?.unit].filter(Boolean) as string[],candidates:recheck.candidates.filter(c=>!c.veto).map(c=>c.id),selection:"provisional",scopes:[...active],trace:"lookahead arrived; leading branch remains provisional"});
      }
    }
    if(active.length){events.push({kind:"scope.unwind",index:Math.max(0,units.length-1),unit:units.at(-1)?.unit??"",neighbors:[],scopes:[],trace:`sequence boundary unwound ${active.join(" -> ")}`});active.length=0;}
    this.scopes.set(source,active);
    return events;
  }
  private effect(verb:string,mode:string) { return ({FRAME:"bound.span",POINT:"defer.target",COUPLE:"bind.state",LINK:"relate",JOIN:"combine",FLIP:"invert.state",HALT:"terminate.flow",REPEAT:"iterate"} as Record<string,string>)[verb] ?? mode; }
  private eventKind(verb:string) { return ({FRAME:"opens.frame",POINT:"references",COUPLE:"couples",LINK:"links",JOIN:"joins",FLIP:"flips",HALT:"halts",REPEAT:"repeats"} as Record<string,string>)[verb] ?? "structural"; }
}

type Truth="yes"|"no"|"unknown";
type ScoredClause=Evaluation&{clause:Clause;unresolved:boolean};
function slotSide(name:string):"left"|"right" { return /^(left|src|subject|antecedent|holder|agent)$/.test(name)?"left":"right"; }
function slotNeighbor(name:string,index:number,units:Profile[]) { return name==="introduced.referent"?units[index+2]:slotSide(name)==="left"?units[index-1]:units[index+1]; }
function inferredRole(left:Profile|undefined,right:Profile|undefined,index:number,units:Profile[],active:string[]) {
  if(left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="inf.process.span")||left?.repertoire.some(c=>c.verb==="COUPLE")) return "process";
  if(left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="referent.span")) return "referent.head";
  if(left?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="depend")&&units[index-2]?.envelope.offers.includes("referent.head")) return "process";
  if(right?.repertoire.some(c=>c.verb==="COUPLE")) return "referent.head";
  if(active.includes("sub.clause")) return "process";
  return left&&right?"modifier":right?"unknown":"entity";
}
function rolesAt(profile:Profile,index:number,units:Profile[]):Set<string> {
  const structural=profile.repertoire.filter(c=>!c.effect.startsWith("adjacency.")),roles=new Set<string>(profile.envelope.offers);
  for(const c of structural) {
    roles.add(c.verb.toLowerCase()); if(c.verb==="FRAME"&&c.scope.mode==="opens") roles.add("frame.opener");
    if(c.verb==="FRAME"&&c.scope.tag==="referent.span") {roles.add("referent.span");roles.add("determiner");}
    if(c.verb==="FRAME"&&c.scope.tag==="inf.process.span") roles.add("process");
    if(c.verb==="COUPLE"&&(c.mode==="copula"||c.mode==="aux")) roles.add("copula"); if(c.verb==="COUPLE"&&c.mode==="aux") roles.add("auxiliary");
    if(c.verb==="POINT") roles.add("pointer"); if(c.scope.tag) roles.add(c.scope.tag);
  }
  if(!structural.length) {
    const left=units[index-1],right=units[index+1];
    const leftReferent=left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="referent.span")??false;
    const leftProcess=left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="inf.process.span")??false;
    if(leftReferent){
      const right=units[index+1],rightStructural=right?.repertoire.some(c=>!c.effect.startsWith("adjacency."))??false;
      const priorFrame=units[index-2]?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="referent.span")??false;
      if(priorFrame&&!rightStructural){roles.add("referent.head");roles.add("referent.span");}
      else if(right&&!rightStructural){roles.add("modifier");}
      else {roles.add("referent.head");roles.add("referent.span");}
    }
    if(leftProcess)roles.add("process");
    if(left?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="depend")&&units[index-2]?.envelope.offers.includes("referent.head"))roles.add("process");
    if(right?.repertoire.some(c=>c.verb==="COUPLE")) {roles.add("referent.head");roles.add("referent.span");}
    if(left?.repertoire.some(c=>c.verb==="COUPLE")){roles.add("process");roles.add("state");}
    if(!leftProcess&&!leftReferent&&left?.repertoire.some(c=>c.verb==="LINK"))roles.add("referent.span");
    if(profile.envelope.frame==="modifier")roles.add("modifier");
  }
  return roles;
}
function makeSnapshot(p:Profile|undefined,index:number,units:Profile[],opens:Map<number,string>,chosen:Map<number,string>,surfaces:string[]):Neighbor|undefined {
  if(!p)return; const alias=surfaces[index]??p.aliases[0]??p.unit,roles=rolesAt(p,index,units),punct=/^[,.;:!?()[\]{}]+$/.test(alias)||/[,.!?;:]$/.test(alias);
  if(punct){roles.add("punctuation");roles.add("clause.boundary");} if(index===0)roles.add("clause.start"); if(index===units.length-1)roles.add("clause.end");
  const potential=p.repertoire.filter(c=>c.verb==="FRAME"&&c.scope.mode==="opens"&&c.scope.tag).map(c=>c.scope.tag!);
  return {unit:p.unit,alias,roles:[...roles].sort(),frame:p.envelope.frame,open:opens.get(index),potential,pending:p.repertoire.filter(c=>!c.effect.startsWith("adjacency.")).length>1&&!chosen.has(index),boundary:punct||index===0||index===units.length-1};
}
function buildContext(units:Profile[],i:number,active:string[],opens:Map<number,string>,chosen:Map<number,string>,surfaces:string[]):Context {
  return {left:makeSnapshot(units[i-1],i-1,units,opens,chosen,surfaces),before:makeSnapshot(units[i-2],i-2,units,opens,chosen,surfaces),right:makeSnapshot(units[i+1],i+1,units,opens,chosen,surfaces),after:makeSnapshot(units[i+2],i+2,units,opens,chosen,surfaces),scopes:[...active]};
}
const accepts=(n:Neighbor,roles:string[])=>roles.some(r=>r==="any"||n.roles.includes(r)||n.frame===r||n.open===r);
const unknownNeighbor=(n:Neighbor)=>n.roles.every(r=>["unknown","entity"].includes(r));
const fallback=(roles:string[],side:"left"|"right")=>roles.some(r=>["any","clause.boundary","punctuation",side==="left"?"clause.start":"clause.end"].includes(r));
function judge(c:Clause,ctx:Context):ScoredClause {
  let score=0,unresolved=false;const matched:string[]=[];
  const veto=(why:string):ScoredClause=>({id:c.id,score,matched:matched,veto:why,clause:c,unresolved:false});
  if(c.scope.mode==="closes"&&c.scope.tag&&!ctx.scopes.includes(c.scope.tag))return veto(`scope:${c.scope.mode}:${c.scope.tag}:not.open`);
  for(const a of c.attachments){
    if(a.side==="inner"||a.side==="outer") {
      if(a.vetoes.some(v=>ctx.scopes.includes(v)))return veto(`"attachment.veto":${a.side}:${a.vetoes.find(v=>ctx.scopes.includes(v))}`);
      if(a.accepts.some(v=>ctx.scopes.includes(v))){score+=2;matched.push(`attachment:${a.side}`);} continue;
    }
    const n=a.side==="left"?ctx.left:ctx.right;
    if(!n){if(a.accepts.length&&!fallback(a.accepts,a.side))return veto(`"required.neighbor.missing":${a.side}.boundary`);continue;}
    const hit=a.vetoes.find(v=>v==="inf.process.span"?n.open===v:n.roles.includes(v)||n.frame===v||n.open===v);if(hit)return veto(`"attachment.veto":${a.side}:${hit}`);
    const tentativeRole=n.pending&&n.frame==="opener"&&!n.open&&a.accepts.includes("frame.opener");
    const latentProcess=n.pending&&n.potential?.includes("inf.process.span")&&a.accepts.includes("process");
    if(tentativeRole||latentProcess){score+=.5;unresolved=true;matched.push(`attachment:${a.side}:pending.neighbor`);}
    else if(accepts(n,a.accepts)){score+=2;matched.push(`attachment:${a.side}`);}else if(unknownNeighbor(n)){score+=.5;unresolved=true;matched.push(`attachment:${a.side}:unknown`);}
  }
  for(const s of c.slots.filter(x=>x.required)){
    const side=slotSide(s.name),n=s.name==="introduced.referent"?ctx.after:side==="left"?ctx.left:ctx.right;
    if(!n){if(!fallback(s.roles,side))return veto(`required.neighbor.missing:${side}.boundary:slot.${s.name}`);continue;}
    if(s.name==="introduced.referent"&&ctx.right?.roles.includes("copula")&&n.frame==="opener"&&n.pending&&n.potential?.includes("inf.process.span")){score++;matched.push("slot:introduced.referent:existential.lookahead");continue;}
    const tentativeRole=n.pending&&n.frame==="opener"&&!n.open&&s.roles.includes("frame.opener");
    const latentProcess=n.pending&&n.potential?.includes("inf.process.span")&&s.roles.includes("process");
    if(tentativeRole||latentProcess){score+=.5;unresolved=true;matched.push(`slot:${s.name}:pending.neighbor`);}
    else if(accepts(n,s.roles)){score++;matched.push(`slot:${s.name}`);}else if(unknownNeighbor(n)){unresolved=true;matched.push(`slot:${s.name}:unknown`);}
  }
  for(const condition of c.conditions){const result=evaluateCondition(condition,ctx);if(result==="yes"){score+=1.5;matched.push(`condition:${condition}`);}else if(result==="unknown")unresolved=true;}
  score+=.25*(c.confidence??0)+(c.status==="supported"?.5:0);
  return {id:c.id,score,matched:matched,clause:c,unresolved};
}
function evaluateCondition(name:string,c:Context):Truth {
  const l=c.left,l2=c.before,r=c.right,r2=c.after,has=(n:Neighbor|undefined,...tags:string[])=>!!n&&tags.some(t=>n.roles.includes(t)||n.frame===t||n.open===t);
  switch(name){
    case "right.is.not.verb.or.copula":return !r?"unknown":has(r,"copula","process","verb")?"no":has(r,"unknown","entity")?"unknown":"yes";
    case "immediately.followed.by.copula.or.process":return !r?"unknown":has(r,"copula","process")?"yes":has(r,"frame.opener","determiner","referent.head")?"no":"unknown";
    case "preceded.by.head.or.predication":return !l?"unknown":has(l,"referent.head","referent.span","copula","couple","pointer")?"yes":l.boundary?"no":"unknown";
    case "left.2.is.determiner.or.frame":return !l2?"unknown":has(l2,"determiner","referent.span","frame.opener")?"yes":"no";
    case "not.preceded.by.determiner":return !l2?"unknown":has(l2,"determiner")?"no":"yes";
    case "right.can.act.as.base.process.or.copula":return !r?"unknown":has(r,"process","copula","modifier")?"yes":has(r,"frame.opener","determiner","referent.head","pointer")?"no":"unknown";
    case "right.opens.referent.or.pointer":return !r?"unknown":has(r,"referent.head","referent.span","frame.opener","pointer","point")?"yes":has(r,"process","copula")?"no":"unknown";
    case "targets.entity.or.purpose":return !r?"unknown":has(r,"referent.head","referent.span","frame.opener","pointer")?"yes":"unknown";
    case "right.is.measure.or.duration":return r&&has(r,"measure","duration")?"yes":"unknown";
    case "right.begins.full.predication":return !r||!r2?"unknown":has(r,"pointer","referent.head","frame.opener","copula")&&has(r2,"copula","process","couple")?"yes":r.boundary?"no":"unknown";
    case "assigns.role.or.likeness":return !r?"unknown":has(r,"referent.head","referent.span","frame.opener","modifier","pointer")?"yes":"unknown";
    case "followed.by.subject.and.predicate":return !r||!r2?"unknown":has(r,"pointer","referent.head","frame.opener")&&has(r2,"copula","process","couple")?"yes":"no";
    case "maps.likeness.without.verb.inflection":return !r?"unknown":has(r,"frame.opener","determiner","pointer","referent.head")?"yes":has(r,"process","couple")?"no":"unknown";
    case "left.is.subject.and.no.aux.precedes":return !l?"unknown":has(l,"referent.head","referent.span","pointer")&&!(l2?.roles.includes("couple")??false)?"yes":l.boundary?"no":"unknown";
    case "immediately.followed.by.copula.and.indefinite.or.new.span":return !r?"unknown":has(r,"copula")?(r2&&has(r2,"frame.opener","determiner")?"yes":r2?"no":"unknown"):"no";
    case "followed.by.copula.or.boundary.not.introducing.new.entity":return !r?"yes":has(r,"copula")?(r2&&has(r2,"frame.opener","determiner")?"no":"yes"):r.boundary?"yes":l&&has(l,"link","process")?"yes":"unknown";
    case "right.opens.referent.without.past.participle.lock":return !r?"unknown":r.open==="inf.process.span"?"no":r.pending&&r.potential?.includes("inf.process.span")?"unknown":has(r,"frame.opener","determiner","referent.head")?"yes":has(r,"process")?"no":"unknown";
    case "right.is.participial.process.or.negation":return !r?"unknown":r.pending&&r.potential?.includes("inf.process.span")?"unknown":has(r,"flip")&&r2&&has(r2,"process")?"yes":has(r,"process")?"yes":has(r,"frame.opener","determiner")?"no":"unknown";
    default:return "unknown";
  }
}
export function choose(profile:Profile,context:Context,margin=MARGIN):Step {
  const candidates=profile.repertoire.map(c=>judge(c,context)).sort((a,b)=>b.score-a.score),viable=candidates.filter(c=>!c.veto),first=viable[0],second=viable[1];
  const visible:Evaluation[]=candidates.map(({id,score,matched,veto})=>({id,score,matched,veto}));
  if(!first)return {unit:profile.unit,deferred:false,candidates:visible};
  const clear=!second||first.score-second.score>=margin,hasLookahead=!!context.after||context.right?.boundary===true||!context.right;
  if(!clear&&context.right?.pending)return {unit:profile.unit,deferred:true,candidates:visible};
  if(clear&&!first.unresolved)return {unit:profile.unit,selected:first.clause.id,deferred:false,candidates:visible};
  if(!hasLookahead)return {unit:profile.unit,deferred:true,candidates:visible};
  // Full window examined: keep the leading interpretation provisional and retain every alternative in the trace.
  return {unit:profile.unit,selected:first.clause.id,deferred:false,provisional:true,candidates:visible};
}
