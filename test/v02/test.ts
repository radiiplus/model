import test from "node:test";
import assert from "node:assert/strict";
import { identity, v02, profile, make } from "../../src/index.js";

const sourceClause=()=>make({id:"source-clause",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"stream",mode:"inside",tag:"shared"},slots:[{name:"left",roles:["participant"],required:true},{name:"right",roles:["participant"],required:true}],evidence:[{source:"s1",span:"train-1"}]});

test("v0.2 identity separates occurrences, reuses compatible profiles, and forks incompatible roles",()=>{
  const registry=new identity.Registry();
  const first=registry.observe({alias:"bank",source:"corpus-a",span:"a1",token:0,roles:["referent"],left:["the"]});
  const repeated=registry.observe({alias:"bank",source:"corpus-a",span:"a2",token:2,roles:["referent"],left:["river"]});
  const otherRole=registry.observe({alias:"bank",source:"corpus-b",span:"b1",token:3,roles:["process"]});
  const contradicted=registry.observe({alias:"bank",source:"corpus-b",span:"b2",token:4,roles:["process"],contradiction:true});
  const processAgain=registry.observe({alias:"bank",source:"corpus-c",span:"c1",token:5,roles:["process"]});
  assert.notEqual(first.occurrence,repeated.occurrence);
  assert.equal(first.profile,repeated.profile);
  assert.notEqual(first.profile,otherRole.profile);
  assert.equal(otherRole.profile,contradicted.profile);
  assert.equal(otherRole.profile,processAgain.profile);
  assert.equal(registry.find("BANK").length,2);
  assert.equal(registry.total,5);
});

test("checkpoint revision appends an immutable trace event with dependent occurrences",()=>{
  const run=new identity.Run(1);
  for(let i=0;i<10;i++){
    const record={occurrence:`occ.${i}`,source:"s",span:"x",token:i,alias:`t${i}`,window:{left:[],right:[],scopes:i?["clause"]:[]},profile:"sp.1",roles:[],status:"candidate" as const};
    run.record(record,{scopes:i?["clause"]:[],provisional:{},dependents:i===0?[2]:[]});
  }
  const oldLength=run.trace.length;
  const revision=run.revise(2,"later attachment veto invalidated an earlier scope",["sp.2"]);
  assert.equal(revision.replayed,0);
  assert.deepEqual(revision.invalidated,[0,9]);
  assert.equal(run.trace.length,oldLength+1);
  assert.equal(run.trace.at(-1)?.kind,"revision");
  assert.equal(run.trace[0].kind,"checkpoint");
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
  const a=sourceClause();
  const b=make({id:"renamed",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"stream",mode:"inside",tag:"interlock"},slots:[{name:"src",roles:["entity"],required:true},{name:"dst",roles:["participant"],required:true}]});
  const aligned=v02.align(a,b,{scopes:{shared:"joint.state",interlock:"joint.state"},roles:{entity:"participant"}});
  assert.equal(aligned.aligned,true);
  assert.ok(aligned.reconciliations.some(x=>x.startsWith("slot.name:")));
  assert.notEqual(JSON.stringify(a.slots),JSON.stringify(b.slots));
});

test("v0.2 partial/full merge is symmetric, idempotent, scope-aware, and preserves originals",()=>{
  const a=profile("sp.a","and"),b=profile("sp.b","dyad");
  const ca=sourceClause(),cb=make({...sourceClause(),id:"other-clause",evidence:[{source:"s2",span:"heldout-1"}]});
  const extra=make({id:"a-only",verb:"HALT",mode:"short.circuit",effect:"short.circuit",scope:{kind:"stream",mode:"inside",tag:"shared"}});
  a.repertoire.push(ca,extra);b.repertoire.push(cb);
  const beforeA=a.repertoire.map(c=>c.id),beforeB=b.repertoire.map(c=>c.id);
  const first=v02.bridge(a,b,"shared");
  const sizeA=a.repertoire.length,sizeB=b.repertoire.length;
  const again=v02.bridge(a,b,"shared");
  const reverse=v02.bridge(b,a,"shared");
  assert.deepEqual(first.shared,again.shared);
  assert.deepEqual(first.shared,reverse.shared);
  assert.equal(a.repertoire.length,sizeA);assert.equal(b.repertoire.length,sizeB);
  assert.ok(first.shared.every(id=>a.repertoire.some(c=>c.id===id)&&b.repertoire.some(c=>c.id===id)));
  assert.ok(beforeA.every(id=>a.repertoire.some(c=>c.id===id))&&beforeB.every(id=>b.repertoire.some(c=>c.id===id)));
  assert.ok(a.repertoire.some(c=>c.id==="a-only"));
  const fullA=profile("sp.fa"),fullB=profile("sp.fb");
  const x=make({id:"x",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"stream",mode:"inside",tag:"shared"},evidence:[{source:"source-a",span:"span-a"}]});
  const y=make({...x,id:"y",evidence:[{source:"source-b",span:"span-b"}]});fullA.repertoire.push(x);fullB.repertoire.push(y);
  fullA.repertoire.push(make({id:"full-a-only",verb:"HALT",mode:"stop",effect:"halt",scope:{kind:"stream",mode:"inside",tag:"shared"}}));
  const full=v02.merge(fullA,fullB,"shared");const fullCount=fullA.repertoire.length;
  const fullRepeat=v02.merge(fullA,fullB,"shared");
  assert.equal(full.kind,"full.merge");assert.equal(fullRepeat.shared.length,1);assert.equal(fullA.repertoire.length,fullCount);
  assert.ok(fullA.repertoire.some(c=>c.id==="x")&&fullB.repertoire.some(c=>c.id==="y"));
  assert.ok(fullA.repertoire.some(c=>c.id==="full-a-only"));
  assert.equal(fullA.repertoire.find(c=>c.id===full.shared[0])?.evidence.length,2);
  fullA.domains.logic={status:"contested",clauses:["x"],guards:["conflict"]};
  assert.equal(v02.merge(fullA,fullB,"shared").kind,"partial.bridge");
  fullA.domains.logic.clauses=["unrelated-clause"];
  assert.equal(v02.merge(fullA,fullB,"shared").kind,"full.merge");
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
