import { profile } from "../profile.js";
import { Occurrence, Checkpoint, Revision, Profile } from "../types.js";

export interface Input {
  alias: string;
  source: string;
  span: string;
  token: number;
  left?: string[];
  right?: string[];
  scopes?: string[];
  roles?: string[];
  vetoed?: string[];
  contradiction?: boolean;
  contradicts?: string[];
}

export class Registry {
  readonly profiles = new Map<string, Profile>();
  readonly aliases = new Map<string, string[]>();
  readonly stats = new Map<string, { observations: number; counts: Record<string,number>; contexts: Set<string>; sources: Set<string>; extra: number; overflow: number }>();
  total = 0;
  private readonly roles = new Map<string, string[][]>();
  private next = 1;
  private occ = 1;

  register(alias:string, item:Profile) {
    const key=norm(alias), ids=this.aliases.get(key)??[];
    if(this.profiles.has(item.unit)) throw new Error(`Profile ID already registered: ${item.unit}`);
    this.profiles.set(item.unit,structuredClone(item));
    this.aliases.set(key,[...ids,item.unit]);
    this.roles.set(item.unit,roles(item));
    this.stats.set(item.unit,{observations:0,counts:{},contexts:new Set(),sources:new Set(),extra:0,overflow:0});
    return item.unit;
  }

  observe(input:Input):Occurrence {
    const key=norm(input.alias), indexed=this.aliases.get(key)??[], seen=[...new Set(input.roles??[])].sort(), mark=sign(seen), vetoed=new Set(input.vetoed??[]);
    let id=indexed.find(unit=>{
      const prior=this.roles.get(unit)!;
      const denied=(input.contradicts?.includes(unit)||false)||(input.contradiction&&unit===indexed[0])||vetoed.has(unit);
      const clash=seen.length>0&&prior.length>0&&!prior.some(roles=>sign(roles)===mark);
      if(denied||clash)this.profiles.get(unit)!.state="tentative";
      return !denied&&!clash;
    });
    if(!id){
      do{id=`sp.${String(this.next++).padStart(4,"0")}`;}while(this.profiles.has(id));
      const item=profile(id,input.alias);this.profiles.set(id,item);this.aliases.set(key,[...indexed,id]);this.roles.set(id,[]);
      this.stats.set(id,{observations:0,counts:{},contexts:new Set(),sources:new Set(),extra:0,overflow:0});
    }
    const item=this.profiles.get(id)!;
    if(item.state==="seed"||input.contradiction||input.contradicts?.includes(id)||vetoed.has(id))item.state="tentative";
    if(!item.aliases.includes(input.alias))item.aliases.push(input.alias);
    const known=this.roles.get(id)!;
    if(seen.length>0&&!known.some(roles=>sign(roles)===mark))known.push(seen);
    for(const role of seen)if(!item.envelope.offers.includes(role))item.envelope.offers.push(role);
    const record:Occurrence={occurrence:`occ.${String(this.occ++).padStart(6,"0")}`,source:input.source,span:input.span,token:input.token,alias:input.alias,window:{left:[...(input.left??[])],right:[...(input.right??[])],scopes:[...(input.scopes??[])]},profile:id,roles:seen,status:input.contradiction||input.contradicts?.includes(id)||vetoed.has(id)?"contradicted":"candidate"};
    this.total++;const stat=this.stats.get(id)!;stat.observations++;
    for(const role of seen)stat.counts[role]=(stat.counts[role]??0)+1;
    const ctx=hash(JSON.stringify(record.window));if(!stat.contexts.has(ctx)){if(stat.contexts.size<64)stat.contexts.add(ctx);else stat.extra++;}
    const src=hash(input.source);if(!stat.sources.has(src)){if(stat.sources.size<32)stat.sources.add(src);else stat.overflow++;}
    return structuredClone(record);
  }

  find(alias:string):Profile[]{return(this.aliases.get(norm(alias))??[]).map(id=>this.profiles.get(id)!);}
}

export class Run {
  readonly checkpoints:Checkpoint[]=[];
  readonly trace:Array<{kind:string;payload:unknown}>=[];
  readonly counts=new Map<string,number>();
  total=0;
  private revision=1;
  private readonly latest=new Map<string,number>();
  constructor(readonly interval=256){if(interval<1)throw new Error("interval must be positive");}
  record(item:Occurrence,state:{scopes:string[];provisional:Record<string,string[]>;dependents?:number[]}):Checkpoint|undefined{
    this.total++;this.counts.set(item.profile,(this.counts.get(item.profile)??0)+1);
    const key=`${item.source}\u0000${item.span}`;this.latest.set(key,Math.max(item.token,this.latest.get(key)??-1));
    if(this.total%this.interval!==0)return undefined;
    return this.checkpoint(item.source,item.span,item.token,state);
  }
  checkpoint(source:string,span:string,token:number,state:{scopes:string[];provisional:Record<string,string[]>;dependents?:number[]}):Checkpoint{
    const item:Checkpoint={checkpoint:`ck.${String(this.checkpoints.length+1).padStart(6,"0")}`,source,span,token,scopes:[...state.scopes],provisional:structuredClone(state.provisional),dependents:[...(state.dependents??[])],total:this.total,length:this.trace.length};
    this.checkpoints.push(item);this.trace.push({kind:"checkpoint",payload:structuredClone(item)});return structuredClone(item);
  }
  revise(token:number,reason:string,replacement:string[]=[],source:string,span:string):Revision{
    if(!source.trim()||!span.trim())throw new Error("Revision requires a source and span.");
    const relevant=this.checkpoints.filter(item=>item.source===source&&item.span===span);
    const point=[...relevant].reverse().find(item=>item.token<=token),deps=relevant.filter(item=>item.dependents.includes(token)).map(item=>item.token);
    const replay=Math.min(point?.token??0,...deps),key=`${source}\u0000${span}`;
    const last=Math.max(token,this.latest.get(key)??token);
    const item:Revision={revision:`rev.${String(this.revision++).padStart(4,"0")}`,invalidated:[replay,last],replayed:replay,reason,replacement:[...replacement]};
    this.trace.push({kind:"revision",payload:structuredClone(item)});return item;
  }
}
function roles(item:Profile) {
  const sets=item.repertoire.map(clause=>[...new Set(clause.slots.flatMap(slot=>slot.roles))].sort()).filter(roles=>roles.length>0);
  if(item.envelope.offers.length)sets.push([...new Set(item.envelope.offers)].sort());
  const unique=new Map(sets.map(roles=>[sign(roles),roles]));
  return [...unique.values()];
}
function sign(roles:string[]) { return JSON.stringify([...roles].sort()); }
function hash(value:string){let h=2166136261;for(let i=0;i<value.length;i++){h^=value.charCodeAt(i);h=Math.imul(h,16777619);}return(h>>>0).toString(16).padStart(8,"0");}
function norm(alias:string){return alias.toLowerCase().replace(/^[“”‘’"([{]+/,"").replace(/[.,!?;:…“”‘’"')}\]]+$/,"");}
