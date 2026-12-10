import { readFile } from "node:fs/promises";
import { Engine } from "../../src/runner.js";

const books = [
  { name: "alice", path: process.argv[2], url: "https://www.gutenberg.org/cache/epub/11/pg11.txt" },
  { name: "frankenstein", path: process.argv[3], url: "https://www.gutenberg.org/cache/epub/84/pg84.txt" },
];

function body(text:string) {
  const clean=text.replace(/^\uFEFF/,"").replace(/\r\n?/g,"\n");
  const start=clean.search(/^\*\*\* START OF (?:THE )?PROJECT GUTENBERG EBOOK.*\*\*\*\s*$/im);
  const end=clean.search(/^\*\*\* END OF (?:THE )?PROJECT GUTENBERG EBOOK.*\*\*\*\s*$/im);
  if(start<0||end<0||end<=start) throw new Error("Could not find the Project Gutenberg start/end markers.");
  const after=clean.indexOf("\n",start);
  return clean.slice(after+1,end).trim();
}

function key(text:string) {
  return text.toLowerCase().replace(/^[“”‘’"([{]+/,"").replace(/[.,!?;:…“”‘’"')}\]]+$/,"");
}

async function text(book:{name:string;path?:string;url:string}) {
  if(book.path) return readFile(book.path,"utf8");
  const response=await fetch(book.url);
  if(!response.ok) throw new Error(`Could not fetch ${book.name}: HTTP ${response.status}. Pass a local Gutenberg text path to retry.`);
  return response.text();
}

async function run(book:{name:string;path?:string;url:string}) {
  const content=body(await text(book));
  const engine=await Engine.load();
  const seeded=new Set([...engine.profiles.values()].flatMap(item=>item.aliases.map(key)));
  const kinds:Record<string,number>={};
  const known=new Set<string>(),unknown=new Set<string>();
  let tokens=0,hits=0,paragraphs=0,selections=0,provisional=0,deferred=0,resolved=0,vetoes=0;
  const chosen:Record<string,number>={};
  const examples:Array<{kind:string;context:string;clause?:string;trace?:string}>=[];
  const sampled:Record<string,number>={};
  const prior=engine.profiles.size;
  const parts=content.split(/\n\s*\n/).map(part=>part.trim()).filter(Boolean);
  for(const part of parts) {
    const words=part.split(/\s+/).filter(Boolean);
    if(!words.length) continue;
    paragraphs++;tokens+=words.length;
    for(const word of words) {
      const alias=key(word);
      if(seeded.has(alias)) hits++;
      else unknown.add(alias);
      known.add(alias);
    }
    const events=await engine.ingest(words,book.name,`${book.name}.${paragraphs}`);
    for(const event of events) {
      kinds[event.kind]=(kinds[event.kind]??0)+1;
      if(event.selection){selections++;chosen[event.kind]=(chosen[event.kind]??0)+1;}
      if(event.selection==="provisional") provisional++;
      if(event.kind==="ambiguous.defer") deferred++;
      if(event.kind==="deferred.resolved") resolved++;
      if(event.kind==="veto.hit") vetoes++;
      const sample=event.kind==="veto.hit"?"veto":event.selection==="provisional"?"provisional":event.selection?event.kind:"";
      if(sample&&(sampled[sample]??0)<2&&examples.length<16){
        sampled[sample]=(sampled[sample]??0)+1;
        const index=event.index,context=words.slice(Math.max(0,index-5),Math.min(words.length,index+6)).join(" ");
        examples.push({kind:event.kind,context,clause:event.clause,trace:event.trace});
      }
    }
  }
  await engine.close();
  return {
    book:book.name,
    tokens,
    paragraphs,
    "distinct.forms":known.size,
    "seed.profiles":prior,
    "created.profiles":engine.profiles.size-prior,
    "seeded.tokens":hits,
    "seeded.token.rate":Number((hits/Math.max(tokens,1)).toFixed(4)),
    "unknown.tokens":tokens-hits,
    "unknown.token.rate":Number(((tokens-hits)/Math.max(tokens,1)).toFixed(4)),
    "distinct.unknown.forms":unknown.size,
    profiles:engine.profiles.size,
    "operator.selections":selections,
    "operator.kinds":chosen,
    "provisional.selections":provisional,
    "deferred.decisions":deferred,
    "resolved.deferrals":resolved,
    "veto.events":vetoes,
    "event.kinds":kinds,
    examples,
  };
}

try {
  const results=[];
  for(const book of books) results.push(await run(book));
  process.stdout.write(JSON.stringify({source:"Project Gutenberg plain text",results},null,2)+"\n");
} catch(error) {
  console.error(error instanceof Error?error.message:error);
  process.exitCode=1;
}
