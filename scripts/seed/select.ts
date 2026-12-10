import { createHash } from "node:crypto";
import { inflateRawSync } from "node:zlib";
import { readFile, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { mkdir } from "node:fs/promises";
import { norm } from "../../src/profile.js";
import { Corpus } from "../../src/types.js";
import { dot, shape } from "../../src/schema.js";

type Artifact = { id:string; path:string|null; split:string; "selection.eligible":boolean; status:string; sha256:string|null };
type Manifest = { files:Artifact[] };
type Word = { form:string; "gloss.count":number; pos:Set<string>; "gloss.frequency":number; families:Set<string>; dependencies:Set<string>; sources:Set<string> };
type Metric = { forms:number; "glossary.coverage":number; cover:number; "resolved.glosses":number; "structural.diversity":number; connectivity:number; "dependency.leverage":number; "network.contribution":number; "resolution.potential":number; "multi.objective":number };

const args=process.argv.slice(2),arg=(name:string,fallback?:string)=>{const i=args.indexOf(name);return i<0?fallback:args[i+1];};
const root=resolve("fixtures/corpora"),manifest=JSON.parse(await readFile(resolve(root,"manifest.json"),"utf8")) as Manifest;
const base=shape(JSON.parse(await readFile("fixtures/data.json","utf8"))) as {base:{full:Corpus}};
const units=new Set(Object.keys(base.base.full.entries).map(norm));
const size=Math.max(1,Number(arg("--count","850"))||850),out=resolve(arg("--out","fixtures/controlled/seed/registry.json")!);
const index=new Map(manifest.files.map(item=>[item.id,item]));
const held=manifest.files.filter(item=>item.split==="held.out");
if(held.some(item=>item["selection.eligible"]))throw new Error("Held-out artifacts must never be eligible for selection.");
const archive=index.get("wordnet.3");
if(!archive?.path||archive.status!=="acquired")throw new Error("Acquired WordNet package is required.");
const path=resolve(root,archive.path),zip=await readFile(path);
if(hash(zip)!==archive.sha256)throw new Error("WordNet checksum does not match the acquired manifest.");
const files=["noun","verb","adj","adv"] as const,entries=unzip(zip);
const records=new Map<string,Word>(),frequency=new Map<string,number>(),totals=new Map<string,number>();
const anchors=new Set(["state","difference","event","transition","boundary","relation"]);
const verbs:Record<string,RegExp>={
  frame:/\b(boundary|border|edge|limit|contain|enclose|surround|span|frame)\b/i,
  point:/\b(refer|reference|indicate|denote|identify|point|target|direct)\b/i,
  couple:/\b(state|condition|become|couple|bind|assign|associate|pair)\b/i,
  link:/\b(relation|relate|connect|link|attach|depend|between)\b/i,
  join:/\b(join|combine|together|unite|merge|collect|aggregate)\b/i,
  flip:/\b(change|alter|reverse|opposite|invert|negate|convert)\b/i,
  halt:/\b(stop|end|cease|halt|terminate|finish|prevent)\b/i,
  repeat:/\b(repeat|again|recur|iterate|cycle|continue|reproduce)\b/i
};

function hash(value:Uint8Array){return createHash("sha256").update(value).digest("hex");}
function fold(value:string){return value.toLowerCase().replace(/[\u2018\u2019]/g,"'").replaceAll("_"," ").trim();}
function unzip(buffer:Buffer):Map<string,string>{
  let end=-1;for(let i=buffer.length-22;i>=Math.max(0,buffer.length-65558);i--)if(buffer.readUInt32LE(i)===0x06054b50){end=i;break;}
  if(end<0)throw new Error("WordNet ZIP has no end-of-directory record.");
  const count=buffer.readUInt16LE(end+10),directory=buffer.readUInt32LE(end+16),result=new Map<string,string>();let offset=directory;
  for(let i=0;i<count;i++){
    if(buffer.readUInt32LE(offset)!==0x02014b50)throw new Error("Invalid WordNet ZIP directory entry.");
    const method=buffer.readUInt16LE(offset+10),compressed=buffer.readUInt32LE(offset+20),size=buffer.readUInt16LE(offset+28),extra=buffer.readUInt16LE(offset+30),comment=buffer.readUInt16LE(offset+32),local=buffer.readUInt32LE(offset+42);
    const name=buffer.toString("utf8",offset+46,offset+46+size);offset+=46+size+extra+comment;
    if(!name.startsWith("wordnet/data.")||!files.some(pos=>name===`wordnet/data.${pos}`))continue;
    const length=buffer.readUInt16LE(local+26),meta=buffer.readUInt16LE(local+28),start=local+30+length+meta,body=buffer.subarray(start,start+compressed);
    const content=method===0?body:method===8?inflateRawSync(body):undefined;if(!content)throw new Error(`Unsupported ZIP compression method ${method}.`);
    result.set(name.split(".").at(-1)!,content.toString("utf8"));
  }
  return result;
}
function tokens(text:string){return text.toLowerCase().replace(/[\u2018\u2019]/g,"'").match(/[\p{L}\p{N}]+(?:'[\p{L}\p{N}]+)?/gu)??[];}
function get(form:string){const key=fold(form);let word=records.get(key);if(!word){word={form:key,"gloss.count":0,pos:new Set(),"gloss.frequency":0,families:new Set(),dependencies:new Set(),sources:new Set()};records.set(key,word);}return word;}

for(const pos of files){
  const file=entries.get(pos);if(!file)throw new Error(`WordNet data.${pos} missing from archive.`);
  for(const line of file.split(/\r?\n/)){
    if(!line||line.startsWith("  "))continue;const bar=line.indexOf("|");if(bar<0)continue;
    const fields=line.slice(0,bar).trim().split(/\s+/);if(fields.length<5||!/^[0-9]+$/.test(fields[0]))continue;
    const count=parseInt(fields[3],16);if(!Number.isFinite(count)||count<1)continue;
    const forms:string[]=[];for(let i=0,start=4;i<count;i++,start+=2){if(fields[start])forms.push(fields[start].replaceAll("_"," "));}
    const gloss=line.slice(bar+1).replace(/"[^"]*"/g," ").trim(),words=tokens(gloss).map(fold);
    for(const key of words)totals.set(key,(totals.get(key)??0)+1);
    const terms=words.filter(key=>key&&!units.has(key)&&/\p{L}/u.test(key));
    const deps=new Set(terms);for(const key of terms)frequency.set(key,(frequency.get(key)??0)+1);
    for(const form of forms){const word=get(form);word.pos.add(pos);word["gloss.count"]++;for(const family of Object.keys(verbs))if(verbs[family].test(`${form} ${gloss}`))word.families.add(family);for(const dep of deps)if(dep!==word.form)word.dependencies.add(dep);}
  }
}

for(const [form,count] of frequency){const word=get(form);word["gloss.frequency"]=count;word.sources.add("gloss.frequency");}
const basic=index.get("basic.english.850");if(basic?.path&&basic.status==="acquired"){
  const text=await readFile(resolve(root,basic.path),"utf8");
  for(const line of text.split(/\r?\n/)){if(!line.trim()||line.trimStart().startsWith("#"))continue;const form=fold(line);if(form&&!units.has(form)){get(form).sources.add("BE850");}}
}
const meta=["act","state","process","cause","effect","part","whole"];
const geometry=["line","point","angle","side","plane","three","triangle"];
for(const form of meta){if(!units.has(form)){get(form).sources.add("tier.0B.meta");}}
for(const form of geometry){if(!units.has(form)){get(form).sources.add("tier.0D.geometry");}}
let status="not.acquired.license.unverified";const oxford=arg("--oxford");
if(oxford){for(const line of (await readFile(resolve(oxford),"utf8")).split(/\r?\n/)){const form=fold(line.split(/\s+/)[0]??"");if(form&&!units.has(form))get(form).sources.add("oxford.3000");}status="provided.by.user";}
else {const item=index.get("oxford.3000");status=item?.status??"not.listed";}

// Add every glossary headword as a source node, then connect its gloss lemmas that are in the candidate union.
const candidates=new Map([...records].filter(([form,word])=>!units.has(form)&&word.sources.size>0));
const adjacency=new Map<string,string[]>(),reverse=new Map<string,string[]>();let edges=0;
for(const [form,word] of candidates){const neighbors=[...word.dependencies].filter(dep=>candidates.has(dep));adjacency.set(form,neighbors);for(const target of neighbors){const list=reverse.get(target)??[];list.push(form);reverse.set(target,list);edges++;}}
const components=scc([...candidates.keys()],adjacency,reverse);
const groups=new Map<number,string[]>();
for(const anchor of anchors){const id=components.component.get(anchor);if(id!==undefined){const list=groups.get(id)??[];list.push(anchor);groups.set(id,list);}}
const cores=new Set<number>();for(const [form,neighbors] of adjacency){const id=components.component.get(form);if(id!==undefined&&(components.sizes[id]>1||neighbors.includes(form)))cores.add(id);}

const pending=new Map<string,number>();for(const form of candidates.keys())pending.set(form,adjacency.get(form)?.length??0);
const selected=new Set<string>(),mandatory=new Map<string,string[]>();
const scores=new Map<string,{score:number;terms:Record<string,number>}>();
const fam=new Map<string,string[]>(),parts=new Map<string,string[]>(),members=new Map<number,string[]>();
for(const [form,word] of candidates){for(const family of word.families){const list=fam.get(family)??[];list.push(form);fam.set(family,list);}for(const pos of word.pos){const list=parts.get(pos)??[];list.push(form);parts.set(pos,list);}const id=components.component.get(form);if(id!==undefined){const list=members.get(id)??[];list.push(form);members.set(id,list);}}
for(const anchor of anchors)if(candidates.has(anchor))mandatory.set(anchor,[`Observable structural grounding anchor (${anchor}).`]);
for(const form of meta)if(candidates.has(form))mandatory.set(form,["Tier-0B meta-word candidate."]);
for(const form of geometry)if(candidates.has(form))mandatory.set(form,["Tier-0D geometry anchor."]);
if(candidates.has("triangle")){
  mandatory.set("triangle",["Geometry frontier root; selected to check its gloss dependency closure."]);
  for(const dep of adjacency.get("triangle")??[])if(candidates.has(dep))mandatory.set(dep,[`Required by triangle gloss: ${dep}.`]);
}
for(const [form,reasons] of mandatory){
  const id=components.component.get(form),anchors=id===undefined?[]:groups.get(id)??[];
  if(id!==undefined&&cores.has(id)&&!anchors.some(anchor=>selected.has(anchor)||anchor===form))continue;
  selected.add(form);candidates.get(form)!.sources.add("mandatory.anchor");candidates.get(form)!.families.add(family(form));
  for(const source of reverse.get(form)??[])if(pending.has(source))pending.set(source,Math.max(0,(pending.get(source)??0)-1));
}

const families=new Set<string>(),checklist=new Set<string>(),reasons=mandatory;
for(const [form,word] of candidates)if(selected.has(form)){for(const family of word.families)families.add(family);for(const pos of word.pos)checklist.add(pos);}
const ranked=[...candidates.values()].sort((a,b)=>b["gloss.frequency"]-a["gloss.frequency"]||a.form.localeCompare(b.form));
const max=Math.max(1,...ranked.slice(0,Math.min(size,ranked.length)).map(word=>word["gloss.frequency"]));
const inmax=Math.max(1,...[...candidates.keys()].map(form=>(reverse.get(form)??[]).length));
const outmax=Math.max(1,...[...candidates.keys()].map(form=>(adjacency.get(form)??[]).length));
const budget=Math.max(size,selected.size);
type Heap={form:string;score:number;version:number};const heap:Heap[]=[],versions=new Map<string,number>(),neighbors=new Map<string,number>();
for(const form of selected)for(const neighbor of [...(adjacency.get(form)??[]),...(reverse.get(form)??[])])neighbors.set(neighbor,(neighbors.get(neighbor)??0)+1);
const higher=(a:Heap,b:Heap)=>a.score>b.score||(a.score===b.score&&a.form<b.form);
function push(item:Heap){heap.push(item);let i=heap.length-1;while(i>0){const p=Math.floor((i-1)/2);if(higher(heap[p],item))break;heap[i]=heap[p];i=p;}heap[i]=item;}
function pop(){const root=heap[0],last=heap.pop();if(!root)return;if(heap.length&&last){let i=0;while(true){const l=i*2+1,r=l+1;if(l>=heap.length)break;const child=r<heap.length&&higher(heap[r],heap[l])?r:l;if(higher(last,heap[child]))break;heap[i]=heap[child];i=child;}heap[i]=last;}return root;}
function eligible(word:Word){const id=components.component.get(word.form),anchors=id===undefined?[]:groups.get(id)??[];return id===undefined||!cores.has(id)||anchors.some(anchor=>selected.has(anchor)||anchor===word.form);}
function refresh(word:string){if(selected.has(word))return;const item=candidates.get(word);if(!item)return;const incoming=reverse.get(word)??[];let last=0,weight=0;for(const source of incoming){const remaining=pending.get(source)??0;if(remaining>0){weight+=1/Math.sqrt(remaining);if(remaining===1)last++;}}
  const structural=([...item.families].filter(family=>!families.has(family)).length/8+[...item.pos].filter(pos=>!checklist.has(pos)).length/4)/2;
  const count=neighbors.get(word)??0,connectivity=count?Math.min(1,Math.log1p(count)/Math.log(8)):0;
  const coverage=Math.min(1,Math.log1p(incoming.length)/Math.log1p(inmax)),leverage=Math.min(1,Math.log1p(weight)/Math.log1p(inmax));
  const network=Math.min(1,Math.log1p((adjacency.get(word)?.length??0)+incoming.length)/Math.log1p(inmax+outmax));
  const resolution=Math.min(1,Math.log1p(last)/Math.log1p(inmax)),frequency=Math.min(1,Math.log1p(item["gloss.frequency"])/Math.log1p(max));
  const score=.22*coverage+.25*structural+.13*connectivity+.18*leverage+.10*network+.12*resolution+.03*frequency;
  const version=(versions.get(word)??0)+1;versions.set(word,version);push({form:word,score,version});
}
for(const word of candidates.keys())refresh(word);
while(selected.size<budget&&selected.size<candidates.size){
  let top:Heap|undefined,word:Word|undefined;
  while(heap.length){const item=pop()!;if(item.version!==versions.get(item.form)||selected.has(item.form))continue;const candidate=candidates.get(item.form)!;if(!eligible(candidate))continue;top=item;word=candidate;break;}
  if(!word||!top)break;
  selected.add(word.form);word.sources.add("multi.objective.selection");
  for(const family of word.families)families.add(family);for(const pos of word.pos)checklist.add(pos);
  const affected=new Set<string>();
  for(const neighbor of [...(adjacency.get(word.form)??[]),...(reverse.get(word.form)??[])]){neighbors.set(neighbor,(neighbors.get(neighbor)??0)+1);affected.add(neighbor);}
  const changed=reverse.get(word.form)??[];
  for(const source of changed){if(pending.has(source))pending.set(source,Math.max(0,(pending.get(source)??0)-1));for(const target of adjacency.get(source)??[])affected.add(target);}
  for(const family of word.families)for(const candidate of fam.get(family)??[])affected.add(candidate);
  for(const pos of word.pos)for(const candidate of parts.get(pos)??[])affected.add(candidate);
  const component=components.component.get(word.form);if(component!==undefined&&anchors.has(word.form))for(const candidate of members.get(component)??[])affected.add(candidate);
  scores.set(word.form,{score:top.score,terms:{}});for(const candidate of affected)refresh(candidate);
}

const picked=[...selected].map(form=>candidates.get(form)!).sort((a,b)=>a.form.localeCompare(b.form));
const words=await prose();
const basis=new Set<string>();if(basic?.path)for(const line of (await readFile(resolve(root,basic.path),"utf8")).split(/\r?\n/)){if(!line.trim()||line.trimStart().startsWith("#"))continue;const form=fold(line);if(form)basis.add(form);}
const baseline=new Set(ranked.slice(0,size).map(word=>word.form));
const chosen=new Set(selected),baselines={"BE850":evaluate(basis),"pure.frequency":evaluate(baseline),selected:evaluate(chosen)};
const unresolved=picked.flatMap(word=>{
  const dependencies=[...word.dependencies].filter(dep=>!units.has(dep));
  const unresolved=dependencies.filter(dep=>!selected.has(dep));
  return unresolved.length?[{form:word.form,"unresolved.dependencies":unresolved}]:[];
});
const triangle=candidates.get("triangle"),deps=[...(triangle?.dependencies??[])].filter(dep=>!units.has(dep));
const frontier={form:"triangle",selected:selected.has("triangle"),dependencies:deps,resolved:deps.filter(dep=>selected.has(dep)),unresolved:deps.filter(dep=>!selected.has(dep)),closed:deps.every(dep=>selected.has(dep))};
const core=new Map<number,string[]>();for(const form of selected){const id=components.component.get(form);if(id!==undefined&&cores.has(id)){const list=core.get(id)??[];list.push(form);core.set(id,list);}}
const loose=[...core].filter(([id])=>!(groups.get(id)??[]).some(anchor=>selected.has(anchor))).map(([id,forms])=>({component:id,forms,"anchor.candidates":groups.get(id)??[]}));
const registry={
  schema:1,kind:"controlled.seed.registry","created.at":new Date().toISOString(),size:picked.length,
  sources:{gloss:{artifact:"wordnet.3",sha256:archive.sha256},candidate:["basic.english.850","oxford.3000"],base:"fixtures/data.json:base.full"},
  objective:{weights:{"explanatory.coverage":.22,"structural.diversity":.25,connectivity:.13,"dynamic.dependency.leverage":.18,"network.contribution":.10,"resolution.potential":.12},"frequency.tiebreak.weight":.03,metric:baselines.selected["multi.objective"],baselines:{BE850:baselines["BE850"]["multi.objective"],"pure.frequency":baselines["pure.frequency"]["multi.objective"],"beats.BE850":baselines.selected["multi.objective"]>baselines["BE850"]["multi.objective"],"beats.pure.frequency":baselines.selected["multi.objective"]>baselines["pure.frequency"]["multi.objective"]}},
  evaluation:{"metric.definition":"Glossary coverage is all WordNet definition tokens (including Layer-0 terms) covered by Layer-0 plus selected forms. Prose coverage is exact normalized token coverage in Alice and Frankenstein. Multi-objective score is the weighted mean of explanatory edge coverage, checklist diversity, induced graph connectivity, selected dependency resolution, network contribution, and gloss resolution potential.",baselines,"gloss.coverage.target.percent":27.2,"prose.coverage.target.percent":28.6,"beats.gloss.target":baselines.selected["glossary.coverage"]>=.272,"beats.prose.target":baselines.selected.cover>=.286,"prose.sources":["usage/alice/11.txt","usage/frankenstein/84.txt"],"held.out.read":false},
  "candidate.pool":{count:candidates.size,"source.counts":Object.fromEntries(["gloss.frequency","BE850","oxford.3000","tier.0B.meta","tier.0D.geometry"].map(source=>[source,[...candidates.values()].filter(word=>word.sources.has(source)).length])),"oxford.status":status},
  "structural.checklist":{"capability.families":[...families].sort(),"capability.families.total":8,"wordnet.pos":[...checklist].sort(),"wordnet.pos.checklist":[...files],"base.upos.checklist":["ADP","AUX","CCONJ","DET","PART","PRON","SCONJ"]},
  graph:{"candidate.nodes":candidates.size,"gloss.edges":edges,"strongly.connected.components":components.sizes.length,"core.components":cores.size,"ungrounded.core.sccs":loose,"grounding.anchors":[...anchors],"grounding.rule":"Every selected nontrivial SCC must contain a selected observable structural anchor."},
  "triangle.frontier":frontier,"unresolved.units":unresolved,
  "unresolved.sources":[...(status==="not.acquired.license.unverified"?["Oxford 3000: not acquired; license unresolved; pass --oxford FILE after clearance."]:[])],
  selected:picked.map(word=>({form:word.form,sources:[...word.sources].sort(),pos:[...word.pos].sort(),"capability.families":[...word.families].sort(),"gloss.frequency":word["gloss.frequency"],rationale:reasons.get(word.form)??`Greedy multi-objective marginal score ${(scores.get(word.form)?.score??0).toFixed(4)}; structural coverage, glossary dependencies, connectivity and resolution potential.`,"selection.score":scores.get(word.form)??null,dependencies:[...word.dependencies].sort()}))
};
await mkdir(dirname(out),{recursive:true});await writeFile(out,`${JSON.stringify(dot(registry),null,2)}\n`);
const report={output:out,"candidate.count":candidates.size,"selected.count":picked.length,"triangle.frontier":frontier,"ungrounded.core.sccs":loose.length,objective:registry.objective,evaluation:registry.evaluation,"unresolved.sources":registry["unresolved.sources"]};
console.log(JSON.stringify(report,null,2));
if(!registry.objective.baselines["beats.BE850"]||!registry.objective.baselines["beats.pure.frequency"]||!registry.evaluation["beats.gloss.target"]||!registry.evaluation["beats.prose.target"]||!frontier.closed||loose.length)throw new Error("Seed selection gate failed; see report above.");

function family(form:string){return Object.entries(verbs).find(([,rule])=>rule.test(form))?.[0]??"link";}
function scc(nodes:string[],adj:Map<string,string[]>,rev:Map<string,string[]>){
  const visited=new Set<string>(),finish:string[]=[];
  for(const start of nodes){if(visited.has(start))continue;visited.add(start);const stack=[{node:start,index:0}];while(stack.length){const top=stack[stack.length-1],next=adj.get(top.node)??[];if(top.index<next.length){const child=next[top.index++];if(!visited.has(child)){visited.add(child);stack.push({node:child,index:0});}}else{finish.push(top.node);stack.pop();}}}
  const component=new Map<string,number>(),sizes:number[]=[];for(let i=finish.length-1;i>=0;i--){const start=finish[i];if(component.has(start))continue;const id=sizes.length,stack=[start];component.set(start,id);let size=0;while(stack.length){const node=stack.pop()!;size++;for(const next of rev.get(node)??[])if(!component.has(next)){component.set(next,id);stack.push(next);}}sizes.push(size);}return {component,sizes};
}
async function prose(){const out:string[]=[];for(const id of ["alice.11","frankenstein.84"]){const item=index.get(id);if(!item?.path||item.split==="held.out")continue;let text=await readFile(resolve(root,item.path),"utf8");const start=text.search(/^\*\*\* START OF (?:THE )?PROJECT GUTENBERG EBOOK.*\*\*\*\s*$/im),end=text.search(/^\*\*\* END OF (?:THE )?PROJECT GUTENBERG EBOOK.*\*\*\*\s*$/im);if(start>=0&&end>start)text=text.slice(text.indexOf("\n",start)+1,end);out.push(...tokens(text).map(fold));}return out;}
function evaluate(forms:Set<string>):Metric{
  const known=new Set([...forms,...units]);let refs=0,hit=0,total=0,settled=0,count=0;
  for(const [form,frequency] of totals){total+=frequency;if(known.has(form))hit+=frequency;}
  for(const [form,neighbors] of adjacency){for(const target of neighbors){if(known.has(target))refs++;}}
  const list=[...forms].map(form=>candidates.get(form)).filter((word):word is Word=>!!word),family=new Set(list.flatMap(word=>[...word.families])),kinds=new Set(list.flatMap(word=>[...word.pos]));
  const variety=(family.size/8+kinds.size/4)/2;
  let weight=0,resolved=0,depcount=0;const neighbors=new Set<string>();
  const pickedset=new Set(list.map(word=>word.form)),seen=new Set<string>();let largest=0;
  for(const word of list){const deps=[...word.dependencies].filter(dep=>!units.has(dep));depcount+=deps.length;const closed=deps.filter(dep=>known.has(dep)).length;if(deps.length&&closed===deps.length)resolved++;weight+=closed;}
  for(const form of pickedset){const linked=[...(adjacency.get(form)??[]),...(reverse.get(form)??[])].some(next=>pickedset.has(next));if(seen.has(form)||!linked)continue;let count=0;const stack=[form];seen.add(form);while(stack.length){const node=stack.pop()!;count++;for(const next of [...(adjacency.get(node)??[]),...(reverse.get(node)??[])])if(pickedset.has(next)&&!seen.has(next)){seen.add(next);stack.push(next);}}largest=Math.max(largest,count);}
  const connectivity=list.length?largest/list.length:0;
  const leverage=depcount?weight/depcount:0;
  for(const word of list)for(const dep of word.dependencies)if(!units.has(dep))neighbors.add(dep);
  const network=Math.min(1,neighbors.size/Math.max(1,candidates.size));
  const resolve=list.length?resolved/list.length:0;
  for(const word of candidates.values())if(word["gloss.count"]){count++;if([...word.dependencies].every(dep=>known.has(dep)))settled++;}
  const coverage=total?hit/total:0;
  const cover=words.length?words.filter(form=>known.has(form)).length/words.length:0;
  const covered=edges?refs/edges:0;
  const score=.22*covered+.25*variety+.13*connectivity+.18*leverage+.10*network+.12*resolve;
  return {forms:forms.size,"glossary.coverage":coverage,cover,"resolved.glosses":count?settled/count:0,"structural.diversity":variety,connectivity,"dependency.leverage":leverage,"network.contribution":network,"resolution.potential":resolve,"multi.objective":score};
}
