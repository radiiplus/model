import { Engine } from "./runner.js";
import { norm } from "./profile.js";
import type { Clause, Event } from "./types.js";

export interface Occurrence {
  "expression.ref":number;
  token:number;
  selection:"selected"|"provisional";
  scopes:string[];
}
export interface Sentence {
  index:number;
  "token.start":number;
  tokens:number;
  "expression.occurrences":Occurrence[];
  "event.counts":Record<string,number>;
}
export interface Paragraph {
  index:number;
  tokens:number;
  sentences:Sentence[];
  "event.counts":Record<string,number>;
}
export interface Document {
  id:string;
  source:string;
  paragraphs:Paragraph[];
  "clause.registry":Array<{unit:string;alias:string;expression:string;clause:Clause}>;
  totals:{tokens:number;sentences:number;expressions:number;selected:number;provisional:number;"demands.required":number;"demands.satisfied":number;"demands.pending":number;"frame.events":number};
  checkpoint:{"completed.paragraphs":number;"total.paragraphs":number;retries:number;"dead.letters":Array<{paragraph:number;attempts:number;error:string}>};
}
export interface Setup {
  "batch.size"?:number;
  retries?:number;
  "on.checkpoint"?:(state:{document:string;"completed.paragraphs":number;"total.paragraphs":number;paragraphs:Paragraph[]})=>void|Promise<void>;
}

/** Builds a text-free sentence/paragraph/document tree from engine clause decisions. */
export async function interpret(core:Engine,id:string,source:string,text:string,opts:Setup={}):Promise<Document>{
  const size=opts["batch.size"]??50,tries=opts.retries??2;
  if(!Number.isInteger(size)||size<1)throw new Error("batch.size must be a positive integer.");
  if(!Number.isInteger(tries)||tries<0)throw new Error("retries must be a nonnegative integer.");
  const content=body(text),raw=content.split(/\n\s*\n/).map(value=>value.trim()).filter(Boolean);
  const paragraphs:Paragraph[]=[],dead:Array<{paragraph:number;attempts:number;error:string}>=[],refs=new Map<string,number>(),records:Array<{unit:string;alias:string;expression:string;clause:Clause}>=[];
  let tokens=0,retried=0,selected=0,provisional=0,required=0,satisfied=0,frames=0;
  for(let from=0;from<raw.length;from+=size){
    const batch=raw.slice(from,from+size);
    for(let offset=0;offset<batch.length;offset++){
      const index=from+offset+1,words=batch[offset].split(/\s+/).filter(Boolean);if(!words.length)continue;
      let run=core.fresh();
      let events:Event[]|undefined,message="",attempt=0;
      for(;attempt<=tries;attempt++){
        run=core.fresh();
        try{events=await run.ingest(words,source,`${id}.p${index}`,"held.out");break;}
        catch(error){message=error instanceof Error?error.message:String(error);if(attempt<tries)retried++;}
      }
      if(!events){dead.push({paragraph:index,attempts:tries+1,error:message});continue;}
      const rows:Sentence[]=sentences(words).map((item,i)=>({index:i+1,"token.start":item.start,tokens:item.words.length,"expression.occurrences":[],"event.counts":{}}));
      const at=(token:number)=>{let found=rows[0];for(const row of rows){if(row["token.start"]>token)break;found=row;}return found;};
      const counts:Record<string,number>={};
      for(const event of events){
        increment(counts,event.kind);const row=at(event.index);increment(row["event.counts"],event.kind);
        if(event.kind==="satisfies.demand")satisfied++;
        if(["opens.frame","closes.frame","scope.unwind"].includes(event.kind))frames++;
        if(event.clause&&(event.selection==="selected"||event.selection==="provisional")){
          const profile=run.profiles.get(event.unit),clause=profile?.repertoire.find(item=>item.id===event.clause);
          if(profile&&clause&&!clause.effect.startsWith("adjacency.")){
            required+=clause.slots.filter(slot=>slot.required).length;
            const item=profile.expressions.find(item=>item.clause.id===clause.id);
            const alias=norm(words[event.index]??profile.aliases[0]??profile.unit),key=`${alias}.${clause.id}`;
            let ref=refs.get(key);
            if(ref===undefined){const copy=structuredClone(clause);copy.evidence=[];ref=records.length;refs.set(key,ref);records.push({unit:profile.unit,alias,expression:item?.expression??`${profile.unit}.${clause.id}`,clause:copy});}
            row["expression.occurrences"].push({"expression.ref":ref,token:event.index,selection:event.selection,scopes:[...(event.scopes??[])]});
            if(event.selection==="selected")selected++;else provisional++;
          }
        }
      }
      tokens+=words.length;
      paragraphs.push({index,tokens:words.length,sentences:rows,"event.counts":counts});
    }
    await opts["on.checkpoint"]?.({document:id,"completed.paragraphs":Math.min(from+size,raw.length),"total.paragraphs":raw.length,paragraphs:structuredClone(paragraphs)});
  }
  const done=Math.min(required,satisfied);
  await core.close();
  return {id,source,paragraphs,"clause.registry":records,totals:{tokens,sentences:paragraphs.reduce((sum,item)=>sum+item.sentences.length,0),expressions:paragraphs.reduce((sum,item)=>sum+item.sentences.reduce((count,row)=>count+row["expression.occurrences"].length,0),0),selected,provisional,"demands.required":required,"demands.satisfied":done,"demands.pending":required-done,"frame.events":frames},checkpoint:{"completed.paragraphs":paragraphs.length,"total.paragraphs":raw.length,retries:retried,"dead.letters":dead}};
}

export function coverage(core:Engine,text:string){
  const known=new Set(core.aliases.keys()),words=body(text).split(/\s+/).filter(Boolean);let covered=0;
  for(const word of words)if(known.has(norm(word)))covered++;
  return {covered,total:words.length,rate:covered/Math.max(1,words.length)};
}

export function sentences(words:string[]):Array<{start:number;words:string[]}>{
  const output:Array<{start:number;words:string[]}>=[];let start=0,current:string[]=[];
  for(let i=0;i<words.length;i++){
    current.push(words[i]);
    const clean=words[i].replace(/["'\u201d\u2019)}\]]+$/g,"").toLowerCase();
    const short=/^(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|fig|inc|ltd|e\.g|i\.e)\.$/.test(clean);
    if(/[.!?]["'\u201d\u2019)}\]]*$/.test(words[i])&&!short){output.push({start,words:current});start=i+1;current=[];}
  }
  if(current.length)output.push({start,words:current});
  if(!output.length&&words.length)output.push({start:0,words:[...words]});
  return output;
}

export function body(text:string){
  const clean=text.replace(/^\uFEFF/,"").replace(/\r\n?/g,"\n"),start=clean.search(/^\*\*\* START OF (?:THE )?PROJECT GUTENBERG EBOOK.*\*\*\*\s*$/im),end=clean.search(/^\*\*\* END OF (?:THE )?PROJECT GUTENBERG EBOOK.*\*\*\*\s*$/im);
  if(start<0||end<=start)throw new Error("Project Gutenberg start/end markers are missing or out of order.");
  return clean.slice(clean.indexOf("\n",start)+1,end).trim();
}

function increment(counts:Record<string,number>,key:string){counts[key]=(counts[key]??0)+1;}
