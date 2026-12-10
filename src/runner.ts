import { readFile } from "node:fs/promises";
import { add, wrap, profile, make, trust, norm } from "./profile.js";
import { Clause, Event, Corpus, Expression, Profile, Verb } from "./types.js";
import { shape } from "./schema.js";
import { Executor } from "./compute.js";

type Seed = Record<string, Record<string,string>>;
export interface Neighbor { unit:string; alias:string; roles:string[]; frame?:string; open?:string; potential?:string[]; pending?:boolean; boundary?:boolean }
export interface Context { left?:Neighbor; before?:Neighbor; right?:Neighbor; after?:Neighbor; scopes:string[] }
export interface Evaluation { id:string; score:number; matched:string[]; veto?:string }
export interface Step { unit:string; selected?:string; deferred:boolean; provisional?:boolean; candidates:Evaluation[] }
export interface Learning { profile:Profile; events:Event[]; expressions:Expression[] }
export const MARGIN=1;
function valid(seed: Seed | Corpus): seed is Corpus { return typeof (seed as Corpus).schema === "number" && !!(seed as Corpus).entries; }
export class Engine {
  readonly profiles = new Map<string, Profile>();
  readonly aliases = new Map<string,string>();
  readonly last:Step[]=[];
  private readonly scopes=new Map<string,string[]>();
  private next = 1;
  private serial:Promise<void>=Promise.resolve();
  constructor(private seed: Seed | Corpus, private gpu: Executor = new Executor(), blank=false) {
    if(blank)return;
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
      const clause = make({id:`${p.unit}:c1`,verb:verb as Verb,mode,effect: this.effect(verb,mode),polarity:verb === "FLIP" ? "negate" : "neutral",scope:{kind:frame?"span":"local",mode:frame?"opens":"inside",tag:frame?"referent.span":undefined},slots: verb === "COUPLE" ? [{name:"left",roles:["participant"],required:true},{name:"right",roles:["state","participant"],required:true}] : [],status:"supported",confidence:0.25,exists:verb!=="COUPLE"});
      p.repertoire.push(clause); p.attachments.push(...clause.attachments); p.envelope.offers.push(verb.toLowerCase());
      if (frame) p.envelope.frame="opener";
    }
  }
  static async load(path = new URL("../fixtures/data.json", import.meta.url),layer:"seed"|"full"="seed") {
    const bundle=shape(JSON.parse(await readFile(path,"utf8"))) as {base:{seed:Seed|Corpus;full:Corpus}};
    return new Engine(layer==="full"?bundle.base.full:bundle.base.seed);
  }
  fresh():Engine { return new Engine(this.seed,this.gpu); }
  async close():Promise<void>{await this.gpu.close();}
  get(alias: string): Profile {
    const normalized=norm(alias); const prior = this.aliases.get(normalized);
    if (prior) { const p=this.profiles.get(prior)!; if(!p.aliases.includes(alias))p.aliases.push(alias);return p; }
    const id=`u.${String(this.next++).padStart(4,"0")}`, p=profile(id,alias); this.profiles.set(id,p); this.aliases.set(normalized,id); return p;
  }
  ingest(input:string|string[],source="stream",span=`span.${Date.now()}`,domain?:string):Promise<Event[]> { return this.queue(()=>this.batch(input,source,span,domain,false)); }
  gloss(input:string|string[],source="gloss",span=`gloss.${Date.now()}`):Promise<Event[]> { return this.queue(()=>this.batch(input,source,span,"gloss",true)); }
  async learn(alias:string,gloss:string,source="gloss",span=`gloss.${Date.now()}`):Promise<Learning> {
    const tokens=gloss.trim().split(/\s+/).filter(Boolean),events=await this.gloss(tokens,source,span),target=this.get(alias),expressions:Expression[]=[];
    target.state="tentative";
    for(const event of events)if(event.kind==="gloss.pending"||event.kind==="veto.hit"||event.selection==="provisional")target.envelope.demands[`pending.gloss:${source}:${span}:${event.index}`]=event.unit;
    for(let index=0;index<this.last.length;index++) {
      const event=events.find(item=>item.index===index&&item.unit===this.last[index].unit),origin=this.profiles.get(this.last[index].unit);
      const step=this.last[index],ids=step.candidates.filter(item=>!item.veto&&(item.id===step.selected||step.provisional||step.deferred||item.matched.length>0)).map(item=>item.id);
      if(!event||!origin)continue;
      if(ids.some(id=>id!==step.selected))target.envelope.demands[`pending.gloss.alternative:${source}:${span}:${index}`]=event.unit;
      for(const selected of ids) {
        const observed=origin.repertoire.find(clause=>clause.id===selected);
        if(!observed||observed.effect.startsWith("adjacency."))continue;
        const id=`gloss:${target.unit}:${span}:${index}:${observed.id}`;
        if(target.expressions.some(item=>item.expression===id))continue;
        const slots=observed.slots.map(slot=>{
          const neighbor=refer(slot.name,observed.verb,index,tokens,this,target.unit);
          if(slot.required&&!neighbor)target.envelope.demands[`pending.gloss.slot:${id}:${slot.name}`]="unresolved";
          return {...slot,...(neighbor?{unit:neighbor}:{})};
        });
        const evidence={source,span,domain:"gloss"};
        const clause=make({...structuredClone(observed),id,slots,status:"emerging",polarity:observed.verb==="FLIP"?"invert":observed.polarity,evidence:[evidence],confidence:0,limits:{cannot:{assume:["unrestricted.substitution"]}},provenance:{origin:"gloss",source,span}});
        const set=traits(clause.verb);
        expressions.push(add(target,wrap(clause,{expression:id,...set,conditions:clause.conditions,limits:{cannot:{assume:["unrestricted.substitution"]}},provenance:{origin:"gloss",source,span},lifecycle:{status:"emerging"}})));
      }
    }
    return {profile:target,events,expressions};
  }
  private queue<T>(work:()=>Promise<T>):Promise<T>{const task=this.serial.then(work,work);this.serial=task.then(()=>undefined,()=>undefined);return task;}

  private copy(input:string|string[]):Engine {
    const copy=new Engine(this.seed,this.gpu,true);
    for(const [id,item] of this.profiles)copy.profiles.set(id,item);
    for(const [alias,id] of this.aliases)copy.aliases.set(alias,id);
    copy.last.push(...structuredClone(this.last));
    for(const [source,items] of this.scopes)copy.scopes.set(source,[...items]);
    copy.next=this.next;
    const tokens=Array.isArray(input)?input:input.trim().split(/\s+/).filter(Boolean);
    for(const token of tokens){const id=this.aliases.get(norm(token)),item=id?this.profiles.get(id):undefined;if(id&&item)copy.profiles.set(id,structuredClone(item));}
    return copy;
  }

  private async batch(input:string|string[],source:string,span:string,domain:string|undefined,gloss:boolean):Promise<Event[]> {
    const copy=this.copy(input),plan:Score[][]=[],steps:Step[]=[];
    await copy.process(input,source,span,domain,gloss,async(word,ctx)=>{
      const items=word.repertoire.map(item=>judge(item,ctx)),step=finish(word,ctx,items,MARGIN);plan.push(items);steps.push(step);return step;
    });
    await this.sum(plan);
    let cursor=0;
    const events=await this.process(input,source,span,domain,gloss,async(word,ctx)=>{
      const at=cursor++,prior=plan[at];if(!prior)throw new Error("GPU score replay produced an unexpected clause batch.");
      const items=word.repertoire.map(item=>judge(item,ctx));
      if(items.length!==prior.length)throw new Error(`GPU score replay candidate count changed for ${word.unit}.`);
      for(let row=0;row<items.length;row++){
        const live=items[row],saved=prior[row];
        if(live.id!==saved.id||JSON.stringify(live.features)!==JSON.stringify(saved.features)||JSON.stringify(live.matched)!==JSON.stringify(saved.matched)||live.veto!==saved.veto||live.unresolved!==saved.unresolved)throw new Error(`GPU score replay state mismatch for ${word.unit}:${live.id}: ${JSON.stringify({live:{features:live.features,matched:live.matched,veto:live.veto,unresolved:live.unresolved},saved:{features:saved.features,matched:saved.matched,veto:saved.veto,unresolved:saved.unresolved}})}.`);
        items[row].score=prior[row].score;
      }
      const step=finish(word,ctx,items,MARGIN),expected=steps[at];
      if(step.selected!==expected.selected||step.deferred!==expected.deferred||step.provisional!==expected.provisional)throw new Error(`GPU replay decision diverged at score batch ${at}: CPU selected ${expected.selected??"none"}, GPU selected ${step.selected??"none"}.`);
      return step;
    });
    if(cursor!==plan.length)throw new Error(`GPU score replay used ${cursor} of ${plan.length} planned clause batches.`);
    return events;
  }

  private async sum(plan:Score[][]):Promise<void>{
    const rows=plan.flat(),width=Math.max(1,...rows.map(item=>item.features.length));
    if(!rows.length)return;
    const limit=this.gpu.opts["batch.bytes"]??8*1024*1024,unit=width*4;
    if(unit>limit)throw new Error(`One clause score row requires ${unit} bytes, above the GPU batch limit ${limit}.`);
    const size=Math.max(1,Math.floor(limit/unit));
    for(let start=0;start<rows.length;start+=size){
      const part=rows.slice(start,start+size),data=new Float32Array(part.length*width);
      for(let row=0;row<part.length;row++)data.set(part[row].features,row*width);
      const result=await this.gpu.sums(data,width);
      for(let row=0;row<part.length;row++){
        const item=part[row],actual=result.values[row];
        if(Math.abs(actual-item.score)>1e-5)throw new Error(`GPU clause score parity failed for ${item.id}: ${actual} != ${item.score}.`);
        item.score=roundScore(actual);
      }
    }
  }

  private async process(input: string | string[], source:string, span:string, domain:string|undefined, gloss:boolean, score?:(word:Profile,ctx:Context)=>Promise<Step>): Promise<Event[]> {
    const tokens = Array.isArray(input) ? input : input.trim().split(/\s+/).filter(Boolean);
    const units=tokens.map(t=>this.get(t)), events:Event[]=[];
    this.last.length=0;
    const active=this.scopes.get(source)??[];
    const opens=new Map<number,string>();
    const chosen=new Map<number,string>(),pending:number[]=[];
    for(let i=0;i<units.length;i++) {
      const p=units[i];
      const evidence={source,span,domain}; const known=gloss?p.repertoire.filter(c=>!c.effect.startsWith("adjacency.")):p.repertoire;
      if (!known.length) {
        if(gloss) {
          p.state="tentative";
          p.envelope.demands[`pending.gloss:${source}:${span}:${i}`]="unresolved";
          this.last.push({unit:p.unit,deferred:true,candidates:[]});
          events.push({kind:"gloss.pending",index:i,unit:p.unit,neighbors:[],selection:"provisional",trace:"Gloss token has no resolved structural profile."});
          continue;
        }
        const left=units[i-1],right=units[i+1]; const role = infer(left,right,i,units,active);
        p.state="tentative"; p.envelope.frame=role === "modifier" ? "modifier" : role === "entity" ? "self.contained" : "unknown";
        p.envelope.offers.push(role); const c=make({id:`${p.unit}:c${p.version}`,verb:"LINK",mode:"observed",effect:`adjacency.${role}`,slots:[{name:"left",roles:left?["any"]:[],required:!!left},{name:"right",roles:right?["any"]:[],required:!!right}],scope:{kind:"local",mode:"inside"},polarity:"neutral",evidence:[evidence],confidence:trust([evidence])}); p.repertoire.push(c);
      }
      const ctx=context(units,i,active,opens,chosen,tokens);
      const view=gloss&&known.length!==p.repertoire.length?{...p,repertoire:known}:p;
      const step=score?await score(view,ctx):await chooseGpu(view,ctx,this.gpu,MARGIN); this.last.push(step);
      const peers=[ctx.left,ctx.right].filter((x):x is Neighbor=>!!x);
      const evaluated=step.candidates;
      if(step.deferred) {
        if(gloss)p.envelope.demands[`pending.gloss:${source}:${span}:${i}`]="ambiguous";
        pending.push(i); const kind="ambiguous.defer";
        events.push({kind,index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),candidates:evaluated.filter(c=>!c.veto).map(c=>c.id),selection:"provisional",trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)} [${c.matched.join(", ")}]`}`).join("; ")||"No clause passed hard gates."});
        continue;
      }
      if(step.provisional) {
        if(gloss)p.envelope.demands[`pending.gloss:${source}:${span}:${i}`]="ambiguous";
        events.push({kind:"provisional.split",index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),candidates:evaluated.filter(c=>!c.veto).map(c=>c.id),selection:"provisional",trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)} [${c.matched.join(", ")}]`}`).join("; ")});
        const tentative=p.repertoire.find(c=>c.id===step.selected);
        if(tentative&&evaluated.filter(c=>!c.veto).length===1) for(const slot of tentative.slots.filter(s=>s.required)) {
          const neighbor=near(slot.name,i,units);if(!neighbor||neighbor.repertoire.some(c=>!c.effect.startsWith("adjacency.")))continue;
          const position=slot.name==="introduced.referent"?i+2:side(slot.name)==="left"?i-1:i+1;
          if(!accepts({unit:neighbor.unit,alias:tokens[position]??neighbor.aliases[0]??neighbor.unit,roles:[...(assign(neighbor,position,units)),...(position===0?["clause.start"]:[]),...(position===units.length-1?["clause.end"]:[])]},slot.roles)) {
            const offered=slot.roles.find(r=>r!=="any");if(offered)neighbor.envelope.demands[`expected.by:${p.unit}`]=offered;
          }
        }
        continue;
      }
      const selected=p.repertoire.find(c=>c.id===step.selected);
      if(!selected) {
        if(gloss)p.envelope.demands[`pending.gloss:${source}:${span}:${i}`]="unresolved";
        events.push({kind:"veto.hit",index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)}`}`).join("; ")||"No clauses in repertoire."});
        continue;
      }
      selected.evidence.push(evidence); selected.confidence=trust(selected.evidence);
      chosen.set(i,selected.id);
      const action:Event={kind:selected.status==="provisional"?"clause.provisional":this.kind(selected.verb),index:i,unit:p.unit,neighbors:peers.map(n=>n.unit),clause:selected.id,candidates:[selected.id],selection:selected.status==="provisional"?"provisional":"selected",trace:evaluated.map(c=>`${c.id}: ${c.veto??`score=${c.score.toFixed(2)} [${c.matched.join(", ")}]`}`).join("; ")}; events.push(action);
      const roles=units.map((unit,index)=>{
        const roles=assign(unit,index,units),surface=tokens[index]??unit.aliases[0]??unit.unit;
        if(/^[,.;:!?()[\]{}]+$/.test(surface)||/[,.!?;:]$/.test(surface)){roles.add("punctuation");roles.add("clause.boundary");}
        if(index===0)roles.add("clause.start"); if(index===units.length-1)roles.add("clause.end");
        return roles;
      });
      for(const slot of selected.slots.filter(s=>s.required)) {
        const neighbor=near(slot.name,i,units); if(!neighbor) continue;
        const position=slot.name==="introduced.referent"?i+2:side(slot.name)==="left"?i-1:i+1;
        const found=roles[position]??assign(neighbor,position,units); const satisfied=slot.roles.includes("any")||slot.roles.some(r=>found.has(r));
        if(satisfied) {
          events.push({kind:"satisfies.demand",index:i,unit:neighbor.unit,neighbors:[p.unit],clause:selected.id,trace:`slot ${slot.name}`});
        }
        else if(!neighbor.repertoire.some(c=>!c.effect.startsWith("adjacency."))) { const offered=slot.roles.find(r=>r!=="any"); if(offered){neighbor.envelope.demands[`expected.by:${p.unit}`]=offered;events.push({kind:"provisional.role",index:i,unit:neighbor.unit,neighbors:[p.unit],clause:selected.id,trace:`provisional role ${offered} from slot ${slot.name}`});} }
      }
      if((selected.scope.mode==="opens"&&selected.verb==="FRAME"||selected.verb==="LINK"&&selected.mode==="depend")&&selected.scope.tag) { active.push(selected.scope.tag);opens.set(i,selected.scope.tag);action.scopes=[...active]; }
      else action.scopes=[...active];
      if(selected.scope.mode==="closes") {
        const tag=selected.scope.tag; const mark=tag?active.lastIndexOf(tag):-1;
        if(mark>=0) active.splice(mark,1);
      }
      if(!known.some(c=>!c.effect.startsWith("adjacency."))) {
        const inferred=assign(p,i,units);
        for(const role of ["referent.head","process","bounded.entity"]) if(inferred.has(role)&&!p.envelope.offers.includes(role)) p.envelope.offers.push(role);
        if(inferred.has("referent.head")) p.envelope.frame="self.contained";
        if(inferred.has("referent.head")&&active.includes("referent.span")&&units[i+1]?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="depend")) {
          const mark=active.lastIndexOf("referent.span"); if(mark>=0){active.splice(mark,1);events.push({kind:"closes.frame",index:i,unit:p.unit,neighbors:[units[i-1]?.unit,units[i+1]?.unit].filter(Boolean) as string[],scopes:[...active],trace:"referent head filled; dependent clause link begins at next unit"});}
        }
      }
      for(let j=pending.length-1;j>=0;j--) {
        const step=pending[j]; if(step>=i) continue;
        const prior=units[step],ctx=context(units,step,active,opens,chosen,tokens),recheck=score?await score(prior,ctx):await chooseGpu(prior,ctx,this.gpu,MARGIN);
        if(recheck.deferred) continue;
        this.last[step]=recheck; pending.splice(j,1);
        const branch=prior.repertoire.find(c=>c.id===recheck.selected);
        if(branch&&!recheck.provisional) {
          branch.evidence.push({source,span,domain});branch.confidence=trust(branch.evidence);chosen.set(step,branch.id);
          if((branch.scope.mode==="opens"&&branch.verb==="FRAME"||branch.verb==="LINK"&&branch.mode==="depend")&&branch.scope.tag){active.push(branch.scope.tag);opens.set(step,branch.scope.tag);}
          events.push({kind:"deferred.resolved",index:step,unit:prior.unit,neighbors:[ctx.left?.unit,ctx.right?.unit].filter(Boolean) as string[],clause:branch.id,candidates:[branch.id],selection:"selected",scopes:[...active],trace:`re-evaluated after token ${i} resolved its structural role`});
        } else events.push({kind:"deferred.provisional",index:step,unit:prior.unit,neighbors:[ctx.left?.unit,ctx.right?.unit].filter(Boolean) as string[],candidates:recheck.candidates.filter(c=>!c.veto).map(c=>c.id),selection:"provisional",scopes:[...active],trace:"lookahead arrived; leading branch remains provisional"});
      }
    }
    if(active.length){events.push({kind:"scope.unwind",index:Math.max(0,units.length-1),unit:units.at(-1)?.unit??"",neighbors:[],scopes:[],trace:`sequence boundary unwound ${active.join(" -> ")}`});active.length=0;}
    this.scopes.set(source,active);
    return events;
  }
  private effect(verb:string,mode:string) { return ({FRAME:"bound.span",POINT:"defer.target",COUPLE:"bind.state",LINK:"relate",JOIN:"combine",FLIP:"invert.state",HALT:"terminate.flow",REPEAT:"iterate"} as Record<string,string>)[verb] ?? mode; }
  private kind(verb:string) { return ({FRAME:"opens.frame",POINT:"references",COUPLE:"couples",LINK:"links",JOIN:"joins",FLIP:"flips",HALT:"halts",REPEAT:"repeats"} as Record<string,string>)[verb] ?? "structural"; }
}

type Truth="yes"|"no"|"unknown";
type Score=Evaluation&{clause:Clause;unresolved:boolean;features:number[]};
function side(name:string):"left"|"right" { return /^(left|src|subject|antecedent|holder|agent)$/.test(name)?"left":"right"; }
function near(name:string,index:number,units:Profile[]) { return name==="introduced.referent"?units[index+2]:side(name)==="left"?units[index-1]:units[index+1]; }
function refer(name:string,verb:Verb,index:number,tokens:string[],engine:Engine,owner:string):string|undefined {
  if((verb==="LINK"||verb==="COUPLE")&&/^(left|src|subject|source|input|holder|agent)$/.test(name))return owner;
  let target=name==="introduced.referent"?index+2:side(name)==="left"?index-1:index+1;
  if(verb==="FRAME"&&side(name)==="right") {
    target=-1;
    for(let i=tokens.length-1;i>index;i--)if(!/^[,.;:!?()[\]{}]+$/.test(tokens[i])){target=i;break;}
  }
  const token=tokens[target];return token?engine.aliases.get(norm(token)):undefined;
}
function traits(verb:Verb) {
  switch(verb) {
    case "FRAME":return {capabilities:["entity"],relations:["referent.span"],transformations:[]};
    case "LINK":return {capabilities:[],relations:["directed"],transformations:[]};
    case "COUPLE":return {capabilities:["auxiliary","process"],relations:[],transformations:["state.transition"]};
    case "JOIN":return {capabilities:[],relations:[],transformations:["composition"]};
    case "FLIP":return {capabilities:[],relations:[],transformations:["polarity.invert"]};
    case "HALT":return {capabilities:[],relations:["boundary"],transformations:[]};
    case "REPEAT":return {capabilities:[],relations:[],transformations:["iteration"]};
    case "POINT":return {capabilities:[],relations:["reference","deixis"],transformations:[]};
  }
}
function infer(left:Profile|undefined,right:Profile|undefined,index:number,units:Profile[],active:string[]) {
  if(right?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="direct")) return "process";
  if(left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="inf.process.span")||left?.repertoire.some(c=>c.verb==="COUPLE")) return "process";
  if(left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="referent.span")) return "referent.head";
  if(left?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="depend")&&units[index-2]?.envelope.offers.includes("referent.head")) return "process";
  if(right?.repertoire.some(c=>c.verb==="COUPLE")) return "referent.head";
  if(active.includes("sub.clause")) return "process";
  return left&&right?"modifier":right?"unknown":"entity";
}
function assign(profile:Profile,index:number,units:Profile[]):Set<string> {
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
    const ref=left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="referent.span")??false;
    const proc=left?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="inf.process.span")??false;
    if(ref){
      const right=units[index+1],structure=right?.repertoire.some(c=>!c.effect.startsWith("adjacency."))??false;
      const frame=units[index-2]?.repertoire.some(c=>c.verb==="FRAME"&&c.scope.tag==="referent.span")??false;
      if(frame&&!structure){roles.add("referent.head");roles.add("referent.span");}
      else if(right&&!structure){roles.add("modifier");}
      else {roles.add("referent.head");roles.add("referent.span");}
    }
    if(proc)roles.add("process");
    if(left?.repertoire.some(c=>c.verb==="LINK"&&c.mode==="depend")&&units[index-2]?.envelope.offers.includes("referent.head"))roles.add("process");
    if(right?.repertoire.some(c=>c.verb==="COUPLE")) {roles.add("referent.head");roles.add("referent.span");}
    if(left?.repertoire.some(c=>c.verb==="COUPLE")){roles.add("process");roles.add("state");}
    if(!proc&&!ref&&left?.repertoire.some(c=>c.verb==="LINK"))roles.add("referent.span");
    if(profile.envelope.frame==="modifier")roles.add("modifier");
  }
  return roles;
}
function snapshot(p:Profile|undefined,index:number,units:Profile[],opens:Map<number,string>,chosen:Map<number,string>,surfaces:string[]):Neighbor|undefined {
  if(!p)return; const alias=surfaces[index]??p.aliases[0]??p.unit,roles=assign(p,index,units),punct=/^[,.;:!?()[\]{}]+$/.test(alias)||/[,.!?;:]$/.test(alias);
  if(punct){roles.add("punctuation");roles.add("clause.boundary");} if(index===0)roles.add("clause.start"); if(index===units.length-1)roles.add("clause.end");
  const potential=p.repertoire.filter(c=>c.verb==="FRAME"&&c.scope.mode==="opens"&&c.scope.tag).map(c=>c.scope.tag!);
  return {unit:p.unit,alias,roles:[...roles].sort(),frame:p.envelope.frame,open:opens.get(index),potential,pending:p.repertoire.filter(c=>!c.effect.startsWith("adjacency.")).length>1&&!chosen.has(index),boundary:punct||index===0||index===units.length-1};
}
function context(units:Profile[],i:number,active:string[],opens:Map<number,string>,chosen:Map<number,string>,surfaces:string[]):Context {
  return {left:snapshot(units[i-1],i-1,units,opens,chosen,surfaces),before:snapshot(units[i-2],i-2,units,opens,chosen,surfaces),right:snapshot(units[i+1],i+1,units,opens,chosen,surfaces),after:snapshot(units[i+2],i+2,units,opens,chosen,surfaces),scopes:[...active]};
}
const accepts=(n:Neighbor,roles:string[])=>roles.some(r=>r==="any"||n.roles.includes(r)||n.frame===r||n.open===r);
const unknown=(n:Neighbor)=>n.roles.every(r=>["unknown","entity"].includes(r));
const fallback=(roles:string[],side:"left"|"right")=>roles.some(r=>["any","clause.boundary","punctuation",side==="left"?"clause.start":"clause.end"].includes(r));
function judge(c:Clause,ctx:Context):Score {
  let score=0,unresolved=false;const matched:string[]=[],features:number[]=[];
  const gain=(value:number)=>{score+=value;features.push(value);};
  const veto=(why:string):Score=>({id:c.id,score,matched:matched,veto:why,clause:c,unresolved:false,features});
  if(c.scope.mode==="closes"&&c.scope.tag&&!ctx.scopes.includes(c.scope.tag))return veto(`scope:${c.scope.mode}:${c.scope.tag}:not.open`);
  for(const a of c.attachments){
    if(a.side==="inner"||a.side==="outer") {
      if(a.vetoes.some(v=>ctx.scopes.includes(v)))return veto(`"attachment.veto":${a.side}:${a.vetoes.find(v=>ctx.scopes.includes(v))}`);
      if(a.accepts.some(v=>ctx.scopes.includes(v))){gain(2);matched.push(`attachment:${a.side}`);} continue;
    }
    const n=a.side==="left"?ctx.left:ctx.right;
    if(!n){if(a.accepts.length&&!fallback(a.accepts,a.side))return veto(`"required.neighbor.missing":${a.side}.boundary`);continue;}
    const hit=a.vetoes.find(v=>v==="inf.process.span"?n.open===v:n.roles.includes(v)||n.frame===v||n.open===v);if(hit)return veto(`"attachment.veto":${a.side}:${hit}`);
    const maybe=n.pending&&n.frame==="opener"&&!n.open&&a.accepts.includes("frame.opener");
    const latent=n.pending&&n.potential?.includes("inf.process.span")&&a.accepts.includes("process");
    if(maybe||latent){gain(.5);unresolved=true;matched.push(`attachment:${a.side}:pending.neighbor`);}
    else if(accepts(n,a.accepts)){gain(2);matched.push(`attachment:${a.side}`);}else {unresolved=true;matched.push(`attachment:${a.side}:incompatible`);}
  }
  for(const s of c.slots.filter(x=>x.required)){
    const edge=side(s.name),n=s.name==="introduced.referent"?ctx.after:edge==="left"?ctx.left:ctx.right;
    if(!n){if(!fallback(s.roles,edge))return veto(`required.neighbor.missing:${edge}.boundary:slot.${s.name}`);continue;}
    if(s.name==="introduced.referent"&&ctx.right?.roles.includes("copula")&&n.frame==="opener"&&n.pending&&n.potential?.includes("inf.process.span")){gain(1);matched.push("slot:introduced.referent:existential.lookahead");continue;}
    const maybe=n.pending&&n.frame==="opener"&&!n.open&&s.roles.includes("frame.opener");
    const latent=n.pending&&n.potential?.includes("inf.process.span")&&s.roles.includes("process");
    if(maybe||latent){gain(.5);unresolved=true;matched.push(`slot:${s.name}:pending.neighbor`);}
    else if(accepts(n,s.roles)){gain(1);matched.push(`slot:${s.name}`);}else {unresolved=true;matched.push(`slot:${s.name}:incompatible`);}
  }
  for(const condition of c.conditions){const result=check(condition,ctx);if(result==="yes"){gain(1.5);matched.push(`condition:${condition}`);}else if(result==="unknown")unresolved=true;}
  gain(.25*(c.confidence??0));if(c.status==="supported")gain(.5);
  return {id:c.id,score,matched:matched,clause:c,unresolved,features};
}
function check(name:string,c:Context):Truth {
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
  return finish(profile,context,profile.repertoire.map(c=>judge(c,context)),margin);
}
export async function chooseGpu(profile:Profile,context:Context,gpu:Executor,margin=MARGIN):Promise<Step> {
  const candidates=profile.repertoire.map(c=>judge(c,context));
  const width=Math.max(1,...candidates.map(item=>item.features.length)),data=new Float32Array(candidates.length*width);
  for(let row=0;row<candidates.length;row++)data.set(candidates[row].features,row*width);
  if(candidates.length){
    const sums=await gpu.sums(data,width);
    for(let row=0;row<candidates.length;row++){
      const expected=candidates[row].features.reduce((total,value)=>total+value,0),actual=sums.values[row];
      if(Math.abs(actual-expected)>1e-5)throw new Error(`GPU clause score parity failed for ${candidates[row].id}: ${actual} != ${expected}.`);
      candidates[row].score=roundScore(actual);
    }
  }
  return finish(profile,context,candidates,margin);
}
function finish(profile:Profile,context:Context,candidates:Score[],margin:number):Step {
  for(const item of candidates)item.score=roundScore(item.score);
  const ranked=[...candidates].sort((a,b)=>b.score-a.score),viable=ranked.filter(c=>!c.veto);
  const accepted=viable.filter(c=>c.matched.length>0||c.clause.exists===true),first=accepted[0],second=accepted[1];
  const visible:Evaluation[]=ranked.map(({id,score,matched,veto})=>({id,score,matched,veto}));
  if(!first)return {unit:profile.unit,deferred:false,candidates:visible};
  const clear=!second||first.score-second.score>=margin,look=!!context.after||context.right?.boundary===true||!context.right;
  if(!clear&&context.right?.pending)return {unit:profile.unit,deferred:true,candidates:visible};
  if(clear&&!first.unresolved)return {unit:profile.unit,selected:first.clause.id,deferred:false,candidates:visible};
  if(!look)return {unit:profile.unit,deferred:true,candidates:visible};
  // Full window examined: keep the leading interpretation provisional and retain every alternative in the trace.
  return {unit:profile.unit,selected:first.clause.id,deferred:false,provisional:true,candidates:visible};
}
function roundScore(value:number){return Math.round(value*1e6)/1e6;}
