import test from "node:test";
import assert from "node:assert/strict";
import { identity, v02, profile, make } from "../../src/index.js";
import { Executor } from "../../src/compute.js";

const seed=()=>make({id:"source-clause",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"stream",mode:"inside",tag:"shared"},slots:[{name:"left",roles:["participant"],required:true},{name:"right",roles:["participant"],required:true}],evidence:[{source:"s1",span:"train-1"}]});

test("v0.2 identity separates occurrences, reuses compatible profiles, and forks incompatible roles",()=>{
  const registry=new identity.Registry();
  const first=registry.observe({alias:"bank",source:"corpus-a",span:"a1",token:0,roles:["referent"],left:["the"]});
  const repeated=registry.observe({alias:"bank",source:"corpus-a",span:"a2",token:2,roles:["referent"],left:["river"]});
  const role=registry.observe({alias:"bank",source:"corpus-b",span:"b1",token:3,roles:["process"]});
  const contradicted=registry.observe({alias:"bank",source:"corpus-b",span:"b2",token:4,roles:["process"],contradiction:true,contradicts:[]});
  const again=registry.observe({alias:"bank",source:"corpus-c",span:"c1",token:5,roles:["process"]});
  assert.notEqual(first.occurrence,repeated.occurrence);
  assert.equal(first.profile,repeated.profile);
  assert.notEqual(first.profile,role.profile);
  assert.equal(role.profile,contradicted.profile);
  assert.equal(role.profile,again.profile);
  assert.equal(registry.find("BANK").length,2);
  assert.equal(registry.total,5);
});

test("checkpoint revision appends an immutable trace event with dependent occurrences",()=>{
  const run=new identity.Run(1);
  for(let i=0;i<10;i++){
    const record={occurrence:`occ.${i}`,source:i<5?"source-a":"source-b",span:"x",token:i<5?i:100+i,alias:`t${i}`,window:{left:[],right:[],scopes:i?["clause"]:[]},profile:"sp.1",roles:[],status:"candidate" as const};
    run.record(record,{scopes:i?["clause"]:[],provisional:{},dependents:i===0?[2]:[]});
  }
  const length=run.trace.length;
  const revision=run.revise(2,"later attachment veto invalidated an earlier scope",["sp.2"],"source-a","x");
  assert.equal(revision.replayed,0);
  assert.deepEqual(revision.invalidated,[0,4]);
  assert.equal(run.trace.length,length+1);
  assert.equal(run.trace.at(-1)?.kind,"revision");
  assert.equal(run.trace[0].kind,"checkpoint");
});

test("identity scopes vetoes to listed profiles and prevents role-set drift",()=>{
  const registry=new identity.Registry();
  const seeded=profile("seed.signal","signal");
  seeded.envelope.offers=["participant"];
  registry.register("signal",seeded);
  const reused=registry.observe({alias:"signal",source:"s",span:"1",token:0,roles:["participant"],vetoed:["unrelated.profile"]});
  assert.equal(reused.profile,"seed.signal");
  assert.equal(registry.profiles.get("seed.signal")?.state,"tentative");
  const fork=registry.observe({alias:"signal",source:"s",span:"2",token:1,roles:["participant"],vetoed:["seed.signal"]});
  assert.notEqual(fork.profile,"seed.signal");
  assert.equal(fork.status,"candidate");

  const rare=new identity.Registry();
  const first=rare.observe({alias:"unit",source:"s",span:"a",token:0,roles:["rare"]});
  const overlap=rare.observe({alias:"unit",source:"s",span:"b",token:1,roles:["rare","common"]});
  const drift=rare.observe({alias:"unit",source:"s",span:"c",token:2,roles:["common","disjoint"]});
  assert.notEqual(first.profile,overlap.profile);
  assert.notEqual(overlap.profile,drift.profile);
});

test("revision bounds invalidation to the requested source and span",()=>{
  const run=new identity.Run(1);
  for(const [source,span,token] of [["a","x",1],["a","y",5],["b","x",100]] as const) {
    run.record({occurrence:`${source}.${span}.${token}`,source,span,token,alias:"t",window:{left:[],right:[],scopes:[]},profile:"sp.1",roles:[],status:"candidate"},{scopes:[],provisional:{},dependents:[token]});
  }
  const revision=run.revise(1,"scoped contradiction",[],"a","x");
  assert.deepEqual(revision.invalidated,[1,1]);
});

test("v0.2 discards occurrence examples and bounds context/checkpoint retention",()=>{
  const registry=new identity.Registry();
  for(let i=0;i<100;i++)registry.observe({alias:"signal",source:`source-${i%8}`,span:`span-${i}`,token:i,left:[`left-${i}`],right:[`right-${i}`],roles:["participant"]});
  const id=registry.aliases.get("signal")![0],stats=registry.stats.get(id)!;
  assert.equal(registry.total,100);
  assert.equal(stats.observations,100);
  assert.equal(stats.contexts.size,64);
  assert.ok(stats.extra>0);
  assert.equal(Object.hasOwn(registry,"occurrences"),false);
  const run=new identity.Run(10);
  for(let i=0;i<100;i++)run.record({occurrence:`ephemeral-${i}`,source:"s",span:"large-doc",token:i,alias:`token-${i}`,window:{left:[],right:[],scopes:[]},profile:id,roles:[],status:"candidate"},{scopes:[],provisional:{}});
  assert.equal(run.total,100);
  assert.equal(run.checkpoints.length,10);
  assert.equal(run.trace.length,10);
  assert.equal(Object.hasOwn(run,"occurrences"),false);
});

test("behavioral alignment reconciles renamed roles separately from canonical signs",()=>{
  const a=seed();
  const b=make({id:"renamed",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"stream",mode:"inside",tag:"interlock"},slots:[{name:"src",roles:["entity"],required:true},{name:"dst",roles:["participant"],required:true}]});
  const aligned=v02.align(a,b,{scopes:{shared:"joint.state",interlock:"joint.state"},roles:{entity:"participant"}});
  assert.equal(aligned.aligned,true);
  assert.ok(aligned.reconciliations.some(x=>x.startsWith("slot.name:")));
  assert.notEqual(JSON.stringify(a.slots),JSON.stringify(b.slots));
});

test("v0.2 partial/full merge is symmetric, idempotent, scope-aware, and preserves originals",()=>{
  const a=profile("sp.a","and"),b=profile("sp.b","dyad");
  const ca=seed(),cb=make({...seed(),id:"other-clause",evidence:[{source:"s2",span:"heldout-1"}]});
  const extra=make({id:"a-only",verb:"HALT",mode:"short.circuit",effect:"short.circuit",scope:{kind:"stream",mode:"inside",tag:"shared"}});
  a.repertoire.push(ca,extra);b.repertoire.push(cb);
  const prior=a.repertoire.map(c=>c.id),past=b.repertoire.map(c=>c.id);
  const first=v02.bridge(a,b,"shared");
  const count=a.repertoire.length,total=b.repertoire.length;
  const again=v02.bridge(a,b,"shared");
  const reverse=v02.bridge(b,a,"shared");
  assert.deepEqual(first.shared,again.shared);
  assert.deepEqual(first.shared,reverse.shared);
  assert.equal(a.repertoire.length,count);assert.equal(b.repertoire.length,total);
  assert.ok(first.shared.every(id=>a.repertoire.some(c=>c.id===id)&&b.repertoire.some(c=>c.id===id)));
  assert.ok(prior.every(id=>a.repertoire.some(c=>c.id===id))&&past.every(id=>b.repertoire.some(c=>c.id===id)));
  assert.ok(a.repertoire.some(c=>c.id==="a-only"));
  const left=profile("sp.fa"),right=profile("sp.fb");
  const x=make({id:"x",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"stream",mode:"inside",tag:"shared"},evidence:[{source:"source-a",span:"span-a"}]});
  const y=make({...x,id:"y",evidence:[{source:"source-b",span:"span-b"}]});left.repertoire.push(x);right.repertoire.push(y);
  left.repertoire.push(make({id:"full-a-only",verb:"HALT",mode:"stop",effect:"halt",scope:{kind:"stream",mode:"inside",tag:"shared"}}));
  const full=v02.merge(left,right,"shared"),size=left.repertoire.length;
  const repeat=v02.merge(left,right,"shared");
  assert.equal(full.kind,"full.merge");assert.equal(repeat.shared.length,1);assert.equal(left.repertoire.length,size);
  assert.ok(left.repertoire.some(c=>c.id==="x")&&right.repertoire.some(c=>c.id==="y"));
  assert.ok(left.repertoire.some(c=>c.id==="full-a-only"));
  assert.equal(left.repertoire.find(c=>c.id===full.shared[0])?.evidence.length,2);
  left.domains.logic={status:"contested",clauses:["x"],guards:["conflict"]};
  assert.equal(v02.merge(left,right,"shared").kind,"partial.bridge");
  left.domains.logic.clauses=["unrelated-clause"];
  assert.equal(v02.merge(left,right,"shared").kind,"full.merge");
});

test("v0.2 GPU merge matches CPU alignment and requires both profiles in full-merge scope",async()=>{
  const one=profile("gpu.left"),two=profile("gpu.right"),three=profile("gpu.left"),four=profile("gpu.right");
  const left=seed(),right=make({...seed(),id:"other",evidence:[{source:"source.b",span:"span.b"}]});
  one.repertoire.push(left);two.repertoire.push(right);three.repertoire.push(structuredClone(left));four.repertoire.push(structuredClone(right));
  const cpu=v02.merge(one,two,"shared"),executor=new Executor({"execution.mode":"auto"});
  const gpu=await v02.gpu.merge(three,four,"shared",{},executor);
  assert.equal(gpu.kind,cpu.kind);
  assert.equal(gpu.parity,true);
  assert.deepEqual(gpu.shared,cpu.shared);
  await executor.close();

  const a=profile("scope.left"),b=profile("scope.right"),x=seed(),y=structuredClone(x);
  y.scope.tag="other";a.repertoire.push(x);b.repertoire.push(y);
  assert.equal(v02.merge(a,b,"shared").kind,"partial.bridge");
  assert.ok(!a.repertoire.some(item=>item.id.startsWith("full:")));
});

test("behavioral veto, diverse held-out evidence, and non-promotion on contradiction",()=>{
  const clause=make({verb:"LINK",mode:"direct",effect:"route",attachments:[{side:"right",accepts:["referent"],vetoes:["process"]}]});
  assert.equal(v02.check(clause,{side:"right",roles:["process"]}).compatible,false);
  const unit=profile("sp.domain");
  const evidence=[
    {source:"train",span:"1",context:"left=process;right=entity",outcome:"confirmed" as const},
    {source:"train",span:"2",context:"left=state;right=entity",outcome:"held.out.hit" as const},
  ];
  assert.equal(v02.facet(unit,"route",["c"],evidence).facet.status,"active");
  const contested=v02.facet(unit,"other",["d"],[...evidence,{source:"test",span:"3",context:"veto",outcome:"contradicted"}]);
  assert.equal(contested.facet.status,"contested");
});

test("contested v0.2 facets remain latched until explicit resolution and demote seeds",()=>{
  const unit=profile("sp.seed");
  const evidence=[
    {source:"s",span:"1",context:"c1",outcome:"held.out.hit" as const},
    {source:"s",span:"2",context:"c2",outcome:"held.out.hit" as const},
  ];
  assert.equal(v02.facet(unit,"route",["c"],evidence).facet.status,"active");
  assert.equal(unit.state,"anchored");
  assert.equal(v02.facet(unit,"route",["c"],[...evidence,{source:"s2",span:"3",context:"bad",outcome:"contradicted"}]).facet.status,"contested");
  assert.equal(unit.state,"tentative");
  assert.equal(v02.facet(unit,"route",["c"],evidence).facet.status,"contested");
  assert.equal(v02.settle(unit,"route","active","reviewed contradiction").status,"active");
});
