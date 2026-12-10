import { split } from "./operations.js";
import { profile as make } from "./profile.js";
import { Profile } from "./types.js";
import { Executor, type Sums } from "./compute.js";

export type Contribution = string;
export interface Proof {
  base: string;
  derived: string;
  contribution: Contribution;
  context: string;
  source: string;
  span: string;
  /** Evidence that this derived unit's meaning invokes the proposed base. */
  "base.referenced": boolean;
  /** Optional competing interpretation, such as agent versus comparative. */
  contrast?: string;
}
export interface Hypothesis {
  id: string;
  affix: string;
  contribution: Contribution;
  evidence: Proof[];
  bases: string[];
  contexts: string[];
  sources: string[];
  spans: string[];
  contrasts: string[];
  productive: boolean;
}
export interface Verdict { accepted: boolean; reason: string; hypothesis: Hypothesis; }
export interface Offer extends Proof {
  word: Profile;
  "base.profile": Profile;
  "morpheme.profile": Profile;
  count: number;
  contexts: number;
  independent: boolean;
  "base.score": number;
  "composition.score": number;
  threshold: number;
}
export interface View {
  view: "compositional" | "emergent";
  gain: number;
  accepted: boolean;
  reason: string;
  hypothesis: Hypothesis;
}
export interface Cache { hypotheses: Hypothesis[]; }
export interface GpuVerdict { verdict: Verdict; backend: Sums["backend"]; parity: boolean; candidates: number }
export interface GpuBatch { verdicts: GpuVerdict[]; backend: Sums["backend"]; parity: boolean; candidates: number }

/** Learns reusable affix contributions from recurring, semantically grounded contrasts. */
export class Morph {
  readonly hypotheses = new Map<string, Hypothesis>();
  readonly "sub.profiles" = new Map<string, Profile>();

  constructor(readonly gpu: Executor = new Executor()) {}

  part(affix:string,contribution:string):Profile {
    const id=tag(affix,contribution),prior=this["sub.profiles"].get(id);
    if(prior)return prior;
    const suffix=id.replace(/[^\p{L}\p{N}]+/gu,".").replace(/^\.|\.$/g,"");
    const item=make(`morph.${suffix}`,`${affix} ${contribution}`);
    this["sub.profiles"].set(id,item);return item;
  }

  observe(input: Proof): Verdict {
    const base=normalize(input.base),derived=normalize(input.derived),contribution=input.contribution.trim();
    if(!base||!derived||!contribution||!input.context.trim()||!input.source.trim()||!input.span.trim())throw new Error("Morphology evidence requires base, derived form, contribution, context, source, and span.");
    const forms=affixes(base,derived);
    if(!forms.length)return {accepted:false,reason:"No boundary-aligned morpheme contribution; substring overlap is insufficient.",hypothesis:empty("",contribution)};
    if(!input["base.referenced"])return {accepted:false,reason:"The evidence does not semantically reference the proposed base.",hypothesis:empty(forms[0],contribution)};
    const evidence={...input,base,derived,contribution,context:input.context.trim(),source:input.source.trim(),span:input.span.trim()};
    const updated=forms.map(affix=>{
      const id=tag(affix,contribution),prior=this.hypotheses.get(id)??empty(affix,contribution);
      if(!prior.evidence.some(item=>same(item)===same(evidence)))prior.evidence.push(evidence);
      prior.bases=[...new Set(prior.evidence.map(item=>item.base))].sort();
      prior.contexts=[...new Set(prior.evidence.map(item=>item.context))].sort();
      prior.sources=[...new Set(prior.evidence.map(item=>item.source))].sort();
      prior.spans=[...new Set(prior.evidence.map(item=>item.span))].sort();
      prior.contrasts=[...new Set(prior.evidence.flatMap(item=>item.contrast?[item.contrast]:[]))].sort();
      prior.productive=prior.bases.length>=2&&prior.contexts.length>=2&&prior.spans.length>=2;
      this.hypotheses.set(id,prior);return prior;
    });
    const productive=updated.filter(item=>item.productive).sort((a,b)=>a.affix.length-b.affix.length||a.affix.localeCompare(b.affix));
    const prior=productive[0]??updated.sort((a,b)=>a.affix.length-b.affix.length||a.affix.localeCompare(b.affix))[0];
    for(const other of this.hypotheses.values())if(other.affix===prior.affix&&other.contribution!==prior.contribution){
      if(!prior.contrasts.includes(other.contribution))prior.contrasts.push(other.contribution);
      if(!other.contrasts.includes(prior.contribution))other.contrasts.push(prior.contribution);
      prior.contrasts.sort();other.contrasts.sort();
    }
    return {accepted:prior.productive,reason:prior.productive?"Productive contribution has recurring grounded evidence across distinct bases and contexts.":"Hypothesis retained, pending recurrence across distinct bases and independent contexts/spans.",hypothesis:structuredClone(prior)};
  }

  /** Uses a GPU reduction to gate productive hypotheses before committing the registry update. */
  async observeGpu(input: Proof): Promise<GpuVerdict> {
    return (await this.observeGpuBatch([input])).verdicts[0];
  }

  /** Applies a whole evidence batch to a trial registry, then commits after one GPU productivity pass. */
  async observeGpuBatch(inputs: Proof[]): Promise<GpuBatch> {
    if (!inputs.length) return { verdicts:[], backend:"cpu", parity:true, candidates:0 };
    const trial = new Morph(this.gpu);
    for (const [id, item] of this.hypotheses) trial.hypotheses.set(id, structuredClone(item));
    const initial = inputs.map(input => trial.observe(input)), items = [...trial.hypotheses.values()];
    if (!items.length) return { verdicts:initial.map(verdict=>({verdict,backend:"cpu",parity:true,candidates:0})), backend:"cpu", parity:true, candidates:0 };
    const data = new Float32Array(items.length * 3);
    for (let row = 0; row < items.length; row++) {
      const item = items[row];
      data[row * 3] = item.bases.length >= 2 ? 1 : 0;
      data[row * 3 + 1] = item.contexts.length >= 2 ? 1 : 0;
      data[row * 3 + 2] = item.spans.length >= 2 ? 1 : 0;
    }
    const result = await this.gpu.sums(data, 3);
    for (let row = 0; row < items.length; row++) {
      const item = items[row], productive = result.values[row] === 3;
      const cpu = item.bases.length >= 2 && item.contexts.length >= 2 && item.spans.length >= 2;
      if (productive !== cpu) throw new Error(`GPU morphology parity failed for ${item.id}.`);
      item.productive = productive;
    }
    this.hypotheses.clear();
    for (const [id, item] of trial.hypotheses) this.hypotheses.set(id, structuredClone(item));
    const verdicts=inputs.map((input,index)=>{
      const forms=affixes(normalize(input.base),normalize(input.derived));
      if(!forms.length||!input["base.referenced"])return {verdict:initial[index],backend:result.backend,parity:true,candidates:items.length};
      const options=forms.map(form=>this.hypotheses.get(tag(form,input.contribution))!).filter(Boolean);
      const picked=options.filter(item=>item.productive).sort((a,b)=>a.affix.length-b.affix.length||a.affix.localeCompare(b.affix))[0]
        ??options.sort((a,b)=>a.affix.length-b.affix.length||a.affix.localeCompare(b.affix))[0];
      const accepted=picked.productive;
      const verdict:Verdict={accepted,reason:accepted?"Productive contribution has recurring grounded evidence across distinct bases and contexts.":"Hypothesis retained, pending recurrence across distinct bases and independent contexts/spans.",hypothesis:structuredClone(picked)};
      return {verdict,backend:result.backend,parity:true,candidates:items.length};
    });
    return {verdicts,backend:result.backend,parity:true,candidates:items.length};
  }

  find(affix:string,contribution:string):Hypothesis|undefined {
    const value=this.hypotheses.get(tag(affix,contribution));
    return value?structuredClone(value):undefined;
  }

  serialize():string{return JSON.stringify({hypotheses:[...this.hypotheses.values()]} satisfies Cache);}
  static restore(text:string):Morph {
    const data=JSON.parse(text) as Cache,registry=new Morph();
    for(const item of data.hypotheses)registry.hypotheses.set(item.id,structuredClone(item));
    return registry;
  }

  compose(input:Offer):View {
    const observation=this.observe(input),hypothesis=observation.hypothesis;
    if(!observation.accepted)return {view:"emergent",gain:input["composition.score"]-input["base.score"],accepted:false,reason:observation.reason,hypothesis};
    const decision=split({count:input.count,contexts:input.contexts,independent:input.independent,base:input["base.score"],score:input["composition.score"],threshold:input.threshold});
    if(!decision.split)return {view:"emergent",gain:decision.gain,accepted:true,reason:"Grounded morpheme is productive, but composition does not clear the split gain gate; preserve the whole-unit interpretation.",hypothesis};
    const edge=`morph:${hypothesis.id}`;
    link(input.word,input["base.profile"],edge,`Productive ${hypothesis.affix} contribution ${hypothesis.contribution}; split gain ${decision.gain.toFixed(4)}.`);
    link(input.word,input["morpheme.profile"],edge,`Reusable morpheme profile ${hypothesis.id}; composition gain ${decision.gain.toFixed(4)}.`);
    attach(input.word,input["base.profile"].unit,edge,decision.gain,input.context);
    attach(input.word,input["morpheme.profile"].unit,edge,decision.gain,input.context);
    return {view:"compositional",gain:decision.gain,accepted:true,reason:"Productive grounded contribution clears the split gain gate; whole-unit identity and properties remain intact.",hypothesis};
  }

  async composeGpu(input:Offer):Promise<{ view:View; backend:Sums["backend"]; parity:boolean }> {
    const result = await this.observeGpu(input), hypothesis = result.verdict.hypothesis;
    if (!result.verdict.accepted) return { view:{view:"emergent",gain:input["composition.score"]-input["base.score"],accepted:false,reason:result.verdict.reason,hypothesis},backend:result.backend,parity:result.parity };
    const decision=split({count:input.count,contexts:input.contexts,independent:input.independent,base:input["base.score"],score:input["composition.score"],threshold:input.threshold});
    if(!decision.split) return { view:{view:"emergent",gain:decision.gain,accepted:true,reason:"Grounded morpheme is productive, but composition does not clear the split gain gate; preserve the whole-unit interpretation.",hypothesis},backend:result.backend,parity:result.parity };
    const edge=`morph:${hypothesis.id}`;
    link(input.word,input["base.profile"],edge,`Productive ${hypothesis.affix} contribution ${hypothesis.contribution}; split gain ${decision.gain.toFixed(4)}.`);
    link(input.word,input["morpheme.profile"],edge,`Reusable morpheme profile ${hypothesis.id}; composition gain ${decision.gain.toFixed(4)}.`);
    attach(input.word,input["base.profile"].unit,edge,decision.gain,input.context);
    attach(input.word,input["morpheme.profile"].unit,edge,decision.gain,input.context);
    return {view:{view:"compositional",gain:decision.gain,accepted:true,reason:"Productive grounded contribution clears the split gain gate; whole-unit identity and properties remain intact.",hypothesis},backend:result.backend,parity:result.parity};
  }
}

function normalize(value:string){return value.toLocaleLowerCase("en-US").replace(/[’‘]/g,"'").replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu,"").trim();}
function affixes(base:string,derived:string):string[] {
  if(base===derived||base.length<3||derived.length<=base.length)return [];
  const candidates:string[]=[];
  // Discover boundary affixes and circumfix-like contributions from the longest shared stem.
  for(let start=0;start+base.length<=derived.length;start++)if(derived.slice(start,start+base.length)===base){
    const prefix=derived.slice(0,start),suffix=derived.slice(start+base.length);
    if(!prefix&&!suffix)continue;
    if(prefix.length<=3&&suffix.length<=5&&prefix.length+suffix.length<=6){
      candidates.push(prefix&&suffix?`${prefix}…${suffix}`:prefix?`^${prefix}`:`-${suffix}`);
      if(prefix)candidates.push(`^${prefix}`);if(suffix)candidates.push(`-${suffix}`);
    }
  }
  // A single edge substitution supports common spelling changes (e.g. reader, kindness).
  for(let trim=0;trim<Math.min(3,base.length-2);trim++){
    const stem=base.slice(0,base.length-trim);
    if(derived.startsWith(stem)){const suffix=derived.slice(stem.length);if(suffix&&suffix.length<=6)candidates.push(`-${suffix}`);}
    if(derived.endsWith(stem)){const prefix=derived.slice(0,derived.length-stem.length);if(prefix&&prefix.length<=3)candidates.push(`^${prefix}`);}
  }
  return [...new Set(candidates)].sort((a,b)=>a.length-b.length||a.localeCompare(b));
}
function tag(affix:string,contribution:string){return `${affix}:${contribution.trim().toLocaleLowerCase("en-US")}`;}
function empty(affix:string,contribution:string):Hypothesis{return {id:tag(affix,contribution),affix,contribution,evidence:[],bases:[],contexts:[],sources:[],spans:[],contrasts:[],productive:false};}
function same(item:Proof){return JSON.stringify([item.base,item.derived,item.contribution,item.context,item.source,item.span,item.contrast??""]);}
function link(from:Profile,to:Profile,shared:string,note:string){
  let link=from.merges.find(item=>item.target===to.unit&&item.kind==="conditional.link");
  if(!link){link={target:to.unit,kind:"conditional.link",shared:[],notes:[]};from.merges.push(link);}
  if(!link.shared.includes(shared))link.shared.push(shared);
  if(!link.notes.includes(note))link.notes.push(note);
}
function attach(word:Profile,part:string,expression:string,gain:number,context:string){
  const item=word.parts.find(value=>value.expression===expression&&value["sub.profile"]===part);
  if(item){if(!item.contribution.added.includes(context)){item.contribution.count++;item.contribution.contexts++;item.contribution.added.push(context);}item.contribution.gain=Math.max(item.contribution.gain,gain);return;}
  word.parts.push({part,selector:"morph.composition","sub.profile":part,expression,contribution:{count:1,contexts:1,added:[context],gain}});
}
