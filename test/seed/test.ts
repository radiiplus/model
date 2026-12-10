import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { build } from "../../scripts/seed/build.js";
import { Engine, choose, make } from "../../src/index.js";
import { shape } from "../../src/schema.js";

test("builder filters content, quarantines bridge forms, and keeps recurring closed-class tags despite incidental content tags",async()=>{
  const input=await readFile(new URL("../../fixtures/candidates/sample.tsv",import.meta.url),"utf8");
  const out=build(input,"tsv","sample");
  assert.ok(out.seed.entries.the); assert.equal(out.seed.entries.the.clauses.length,1);
  assert.equal(out.seed.entries.that.clauses.length,3);
  assert.equal(out.seed.entries.to.clauses.length,2);
  assert.equal(out.seed.entries.lamp,undefined);
  assert.ok(out.review["reviewed.structural.overrides"].some(x=>x.form==="like"));
  assert.ok(out.seed.entries.can);
  assert.ok(out.review["open.tag.collisions"].can["ignored.open.tags"].NOUN);
  assert.equal(out.review.counts["seeded.forms"],23);
});

test("CoNLL-U source format maps UPOS without exporting lemma or definition fields",()=>{
  const out=build("1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t.\t.\n2\tThe\tthe\tDET\tDT\tDefinite=Def\t3\tdet\t.\t.\n3\tThe\tthe\tDET\tDT\tDefinite=Def\t4\tdet\t.\t.\n4\tarrived\tarrive\tVERB\tVBD\tTense=Past\t0\troot\t.\t.","conllu","test conllu");
  assert.ok(out.seed.entries.the); assert.equal(out.seed.entries.arrived,undefined);
  assert.equal("lemma" in out.seed.entries.the,false);
});

test("engine loads structured full-seed entries",async()=>{
  const input=await readFile(new URL("../../fixtures/candidates/sample.tsv",import.meta.url),"utf8");
  const {seed}=build(input,"tsv","sample"); const e=new Engine(seed);
  assert.ok(e.profiles.get(e.aliases.get("that")!)?.repertoire.some(c=>c.verb==="POINT"));
});

test("repeated surface profile uses the right occurrence index when checking slot roles",async()=>{
  const link=make({id:"edge",verb:"LINK",mode:"edge",effect:"touch",slots:[{name:"right",roles:["clause.end"],required:true}]});
  const seed={schema:1,source:{name:"test",format:"test"},entries:{x:{tier:"0A" as const,aliases:["x"],clauses:[]},y:{tier:"0A" as const,aliases:["y"],clauses:[link]}}};
  const events=await new Engine(seed).ingest(["x","y","x"],"repeat","repeat-span");
  assert.ok(events.some(e=>e.kind==="satisfies.demand"&&e.index===1&&e.unit===events.find(x=>x.index===2)?.unit));
});

test("provisional demands use a valid expected.by key",async()=>{
  const link=make({id:"need-process",verb:"LINK",mode:"edge",effect:"touch",slots:[{name:"right",roles:["process"],required:true}]});
  const seed={schema:1,source:{name:"test",format:"test"},entries:{y:{tier:"0A" as const,aliases:["y"],clauses:[link]}}};
  const engine=new Engine(seed); await engine.ingest(["y","x"],"demand","demand-span");
  const x=engine.profiles.get(engine.aliases.get("x")!)!;
  assert.ok(Object.keys(x.envelope.demands).some(key=>key.startsWith("expected.by:")));
  assert.ok(Object.keys(x.envelope.demands).every(key=>!key.includes('"')));
});

test("generated EWT Layer 0 dataset loads all profiles and retains key multi-clause forms",async()=>{
  const bundle=shape(JSON.parse(await readFile(new URL("../../fixtures/data.json",import.meta.url),"utf8")));
  const seed=bundle.base.full;
  const engine=new Engine(seed);
  assert.equal(Object.keys(seed.entries).length,206);
  assert.equal(engine.profiles.size,205); // vs and vs. normalize to one observed unit.
  for(const [form,count] of [["that",3],["to",2],["for",3],["as",2],["like",2],["there",2],["have",2]] as const) {
    assert.equal(engine.profiles.get(engine.aliases.get(form)!)?.repertoire.length,count,form);
  }
  for(const entry of Object.values(seed.entries) as Array<{clauses:import("../../src/types.js").Clause[]}>)for(const clause of entry.clauses){
    assert.ok(clause.attachments.every(a=>!a.accepts.includes("any")),clause.id);
    assert.ok(clause.slots.every(s=>!s.required||!s.roles.includes("any")),clause.id);
  }
});

test("tricky closed-class forms retain guarded alternatives and context selects them",async()=>{
  const input=await readFile(new URL("../../fixtures/candidates/sample.tsv",import.meta.url),"utf8");
  const {seed}=build(input,"tsv","sample");
  for(const [form,count] of [["that",3],["to",2],["for",3],["as",2],["like",2],["there",2],["have",2]] as const) assert.equal(seed.entries[form].clauses.length,count,form);
  assert.equal(seed.entries.like.clauses.find(c=>c.mode==="copula")?.status,"provisional");
  const trace=async(text:string,index:number)=>(await new Engine(seed).ingest(text,"s",text)).filter(e=>e.index===index);
  assert.ok((await trace("that door",0)).some(e=>e.kind==="opens.frame"&&e.clause?.includes(":FRAME:")||e.kind==="provisional.split"&&e.candidates?.some(id=>id.includes(":FRAME:"))));
  assert.ok((await trace("that little box",0)).some(e=>e.kind==="provisional.split"&&e.candidates?.some(id=>id.includes(":FRAME:"))));
  assert.ok((await trace("the key that was closed",2)).some(e=>e.kind==="links"&&e.clause?.includes(":LINK:")));
  assert.ok((await trace("to run",0)).some(e=>e.kind==="opens.frame"&&e.clause?.includes(":FRAME:")));
  const directional=new Engine(seed); const events=await directional.ingest("walked to the garden","s","to-target");
  assert.ok(events.some(e=>e.index===1&&e.kind==="links"&&e.clause?.includes(":LINK:")));
  assert.ok(directional.last[1].candidates.some(c=>c.veto?.includes("determiner")));
  assert.ok((await trace("there was a hole",0)).some(e=>e.kind==="opens.frame"&&e.clause?.includes(":FRAME:")));
  assert.ok((await trace("in there",1)).some(e=>e.kind==="references"&&e.clause?.includes(":POINT:")));
  assert.ok((await trace("she has a plan",1)).some(e=>e.kind==="couples"&&e.clause?.includes(":assign:")));
  assert.ok((await trace("they have arrived",1)).some(e=>e.kind==="couples"&&e.clause?.includes(":aux:")));
  const to=directional.profiles.get(directional.aliases.get("to")!)!;
  const deferred=choose(to,{left:{unit:"x",alias:"walked",roles:[],boundary:false},right:{unit:"y",alias:"unknown",roles:[],boundary:false},scopes:[]});
  assert.equal(deferred.deferred,true);
  const resolved=choose(to,{left:{unit:"x",alias:"walked",roles:[],boundary:false},right:{unit:"y",alias:"open",roles:["process"],boundary:false},after:{unit:"z",alias:"the",roles:["determiner","frame.opener","referent.span"],frame:"opener",boundary:false},scopes:[]});
  assert.equal(resolved.selected?.includes(":FRAME:"),true);
});

test("packed sentence defers had, resolves the infinitive frame, closes the referent span, and unwinds scopes",async()=>{
  const input=await readFile(new URL("../../fixtures/candidates/sample.tsv",import.meta.url),"utf8");
  const {seed}=build(input,"tsv","sample"); const engine=new Engine(seed);
  const events=await engine.ingest("There had to be a key that opened it.","trace","packed-sentence");
  assert.ok(events.some(e=>e.index===0&&e.kind==="opens.frame"&&e.scopes?.includes("existential.clause")));
  assert.ok(events.some(e=>e.index===1&&e.kind==="ambiguous.defer"));
  assert.ok(events.some(e=>e.index===1&&e.kind==="deferred.resolved"&&e.clause?.includes(":aux:")));
  assert.ok(events.some(e=>e.index===2&&e.kind==="opens.frame"&&e.scopes?.includes("inf.process.span")));
  assert.ok(events.some(e=>e.index===3&&e.kind==="couples"&&e.clause?.includes(":copula:")));
  assert.ok(events.some(e=>e.index===5&&e.kind==="closes.frame"&&!e.scopes?.includes("referent.span")));
  assert.ok(events.some(e=>e.index===6&&e.kind==="links"&&e.clause?.includes(":depend:")));
  assert.ok(engine.last[6].candidates.some(c=>c.id.includes("that:FRAME")&&c.veto?.includes("process")));
  assert.ok(events.some(e=>e.index===8&&e.kind==="references"&&e.clause?.includes(":it:")));
  assert.ok(events.some(e=>e.kind==="scope.unwind"&&e.scopes?.length===0));
  assert.deepEqual(engine.last[1].selected,"seed:had:COUPLE:aux:mark.completed.process.state");
});

test("punctuated pointers reuse the base profile and possessive had survives an open infinitive scope",async()=>{
  const bundle=shape(JSON.parse(await readFile(new URL("../../fixtures/data.json",import.meta.url),"utf8")));
  const seed=bundle.base.full;
  const pointer=new Engine(seed);
  const trace=await pointer.ingest("She saw it.”","punct","quoted-period");
  const it=pointer.aliases.get("it");
  assert.ok(pointer.profiles.get(it!)?.aliases.includes("it.”"));
  assert.ok(trace.some(e=>e.index===2&&e.kind==="references"&&e.unit===it));
  assert.ok(pointer.last[2].candidates.some(c=>c.id.includes(":it:POINT:")));

  const engine=new Engine(seed);
  const possessive=await engine.ingest("They wanted to say she had a key.","had-scope","possessive-in-scope");
  const event=possessive.find(e=>e.index===5&&e.kind==="couples");
  assert.ok(event?.clause?.includes(":assign:"));
  assert.ok(engine.last[5].candidates.some(c=>c.id.includes(":assign:")&&!c.veto));
  const aspect=await engine.ingest("They had to run.","had-scope","aspect-in-scope");
  assert.ok(aspect.some(e=>e.index===1&&e.kind==="deferred.resolved"&&e.clause?.includes(":aux:")));
});
