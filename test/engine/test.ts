import test from "node:test";
import assert from "node:assert/strict";
import { Engine, Acquire, Demands, Usage, Morph, Executor, canon, profile, make, wrap, add, correspond, encode, decode, bridge, merge, split, facet, settle, choose, chooseGpu, norm } from "../../src/index.js";

test("seed scaffolding remains profiled and unknown units receive opaque IDs and affordances", async()=>{
  const e=await Engine.load(); const events=await e.ingest("the small lamp is here","s","span1");
  assert.ok(events.some(x=>x.kind==="opens.frame"));
  const the=e.profiles.get(e.aliases.get("the")!)!; assert.equal(the.repertoire[0].verb,"FRAME");
  const lamp=e.profiles.get(e.aliases.get("lamp")!)!; assert.match(lamp.unit,/^u.\d+$/); assert.ok(lamp.envelope.offers.length);
  assert.ok(e.profiles.size > 0);
});

test("batched GPU clause scoring matches CPU decisions and candidate scores",async()=>{
  const word=profile("gpu.score","as"),clause=make({id:"score.one",verb:"LINK",mode:"depend",effect:"relate",slots:[{name:"right",roles:["process"],required:true}],status:"supported",confidence:.75});
  word.repertoire.push(clause);
  const context={right:{unit:"gpu.process",alias:"reads",roles:["process"],boundary:false},scopes:[]},cpu=choose(word,context),executor=new Executor({"execution.mode":"auto"});
  const gpu=await chooseGpu(word,context,executor);
  assert.deepEqual(gpu,cpu);
  await executor.close();
});

test("ingest batches every ordered clause decision and replays exact CPU state",async()=>{
  class Batch extends Executor {
    calls=0;
    override async sums(data:Float32Array,width:number){this.calls++;return super.sums(data,width);}
  }
  const seed={FRAME:{the:"entity"},COUPLE:{is:"copula"}},device=new Batch({"execution.mode":"auto","batch.bytes":4096}),gpu=new Engine(seed,device),cpu=new Engine(seed,new Executor({"execution.mode":"prefer.cpu","batch.bytes":4096}));
  const actual=await gpu.ingest("the river is blue","source","span"),expected=await cpu.ingest("the river is blue","source","span");
  assert.deepEqual(actual,expected);
  assert.equal(gpu.last.length,cpu.last.length);
  for(let index=0;index<gpu.last.length;index++){
    const one=gpu.last[index],two=cpu.last[index];
    assert.deepEqual({unit:one.unit,selected:one.selected,deferred:one.deferred,provisional:one.provisional,candidates:one.candidates.map(item=>({id:item.id,matched:item.matched,veto:item.veto}))},{unit:two.unit,selected:two.selected,deferred:two.deferred,provisional:two.provisional,candidates:two.candidates.map(item=>({id:item.id,matched:item.matched,veto:item.veto}))});
    for(let row=0;row<one.candidates.length;row++)assert.equal(one.candidates[row].score,two.candidates[row].score);
  }
  assert.equal(device.calls,1);
  await gpu.close();await cpu.close();
});

test("canonical signs normalize unordered slots",()=>{
  const a=make({verb:"JOIN",mode:"coord",effect:"combine",slots:[{name:"right",roles:["b","a"],required:true},{name:"left",roles:["any"],required:true}]});
  const b=make({verb:"JOIN",mode:"coord",effect:"combine",slots:[{name:"left",roles:["any"],required:true},{name:"right",roles:["a","b"],required:true}]});
  assert.equal(canon(a).signature,canon(b).signature);
});

test("canonical signs include attachments and conditions",()=>{
  const a=make({verb:"LINK",mode:"direct",effect:"bind",conditions:["ready"],attachments:[{side:"right",accepts:["process"],vetoes:[]}]});
  const b=make({verb:"LINK",mode:"direct",effect:"bind",conditions:["ready"],attachments:[{side:"right",accepts:["referent"],vetoes:[]}]});
  assert.notEqual(canon(a).signature,canon(b).signature);
  assert.notEqual(canon(a).signature,canon(make({...a,conditions:["other"]})).signature);
});

test("incompatible present neighbors remain unresolved and unmatched clauses cannot commit",()=>{
  const p=profile("u.test");
  p.repertoire.push(make({id:"role",verb:"LINK",mode:"direct",effect:"bind",slots:[{name:"right",roles:["process"],required:true}]}));
  const incompatible=choose(p,{right:{unit:"x",alias:"x",roles:["determiner"],boundary:false},scopes:[]});
  assert.equal(incompatible.selected,undefined);
  assert.ok(incompatible.candidates[0].matched.includes("slot:right:incompatible"));
  const empty=profile("u.empty");
  empty.repertoire.push(make({id:"empty",verb:"LINK",mode:"edge",effect:"edge",slots:[{name:"right",roles:["clause.boundary"],required:true}]}));
  assert.equal(choose(empty,{scopes:[]}).selected,undefined);
  const existence=profile("u.exists");
  existence.repertoire.push(make({id:"exists",verb:"POINT",mode:"exist",effect:"exist",exists:true}));
  assert.equal(choose(existence,{scopes:[]}).selected,"exists");
});

test("normalization folds case, apostrophes and edge punctuation while preserving punctuation tokens",()=>{
  assert.equal(norm("(DON’T!)"),norm("don't"));
  assert.equal(norm("vs."),norm("VS"));
  assert.notEqual(norm("/"),norm(")"));
});

test("partial merge preserves divergent clauses and bridges shared behavior",()=>{
  const a=profile("u.a","and"), b=profile("u.b","&&"), c=profile("u.c","∧");
  const join=make({id:"j",verb:"JOIN",mode:"coord",effect:"combine"});
  a.repertoire.push(structuredClone(join),make({verb:"HALT",mode:"short.circuit",effect:"short.circuit"}));
  b.repertoire.push(structuredClone(join),make({verb:"HALT",mode:"short.circuit",effect:"short.circuit"}));
  c.repertoire.push(structuredClone(join),make({verb:"JOIN",mode:"commutative",effect:"combine"}));
  bridge(a,b); bridge(a,c);
  assert.ok(a.repertoire.some(x=>x.id.startsWith("bridge:")));
  assert.ok(b.repertoire.some(x=>x.effect==="short.circuit")); assert.ok(c.repertoire.some(x=>x.mode==="commutative"));
});

test("bridge is idempotent and order stable; scoped full merge requires both sides",()=>{
  const a=profile("a"),b=profile("b");
  const c=make({id:"same",verb:"JOIN",mode:"coord",effect:"combine",scope:{kind:"span",mode:"inside",tag:"shared"}});
  a.repertoire.push(structuredClone(c)); b.repertoire.push(structuredClone(c));
  const first=bridge(a,b,"shared"),reverse=bridge(b,a,"shared");
  assert.deepEqual(first.shared,reverse.shared);
  assert.equal(a.repertoire.filter(x=>x.id.startsWith("bridge:")).length,1);
  const outside=profile("c"); outside.repertoire.push(make({...c,id:"outside",scope:{kind:"span",mode:"inside",tag:"other"}}));
  assert.equal(merge(a,outside,"shared").kind,"partial.bridge");
});

test("conflicting polarity or attachment veto blocks full merge",()=>{
  const a=profile("a"),b=profile("b");
  a.repertoire.push(make({verb:"FLIP",mode:"negate",effect:"invert",polarity:"negate",scope:{kind:"local",mode:"inside",tag:"logic"}}));
  b.repertoire.push(make({verb:"FLIP",mode:"negate",effect:"invert",polarity:"invert",scope:{kind:"local",mode:"inside",tag:"logic"}}));
  const out=merge(a,b,"logic"); assert.equal(out.kind,"partial.bridge"); assert.ok("reason" in out);
});

test("domain facets promote independently and split gate rejects non-compositional slice",()=>{
  const p=profile("arrow"); const clauses=["s1","s2"].map(span=>make({id:span,verb:"LINK",mode:"direct",effect:"map",evidence:[{source:"s",span:span,domain:"logic"}]}));
  assert.equal(facet(p,"logic",clauses).status,"active");
  assert.equal(facet(p,"code",[clauses[0]]).status,"provisional");
  assert.equal(split({count:4,contexts:3,independent:false,base:.6,score:.9,threshold:.05}).split,false);
  assert.equal(split({count:3,contexts:2,independent:true,base:.6,score:.8,threshold:.05}).split,true);
});

test("contested baseline facets stay latched until an explicit resolution and demote profile state",()=>{
  const p=profile("lifecycle");
  const evidence=(id:string,span:string)=>make({id,verb:"LINK",mode:"direct",effect:"map",evidence:[{source:"source",span} ]});
  const first=evidence("first","one"),second=evidence("second","two");
  assert.equal(facet(p,"logic",[first,second]).status,"active");
  assert.equal(p.state,"anchored");
  assert.equal(facet(p,"logic",[first],true).status,"contested");
  assert.equal(p.state,"tentative");
  assert.equal(facet(p,"logic",[first,second]).status,"contested");
  assert.throws(()=>settle(p,"logic","active","  "),/resolution reason/);
  assert.equal(settle(p,"logic","active","reviewed evidence").status,"active");
});

test("expressions round-trip with separate identities and one-way capability correspondence",()=>{
  const left=profile("profile.left"),right=profile("profile.right");
  const child=add(left,wrap(make({id:"clause.child",verb:"LINK",mode:"direct",effect:"map"}),{expression:"expr.child",capabilities:["route"]}));
  const parent=add(left,wrap(make({id:"clause.parent",verb:"JOIN",mode:"coord",effect:"combine"}),{expression:"expr.parent",composition:{"sub.profiles":[child.expression]}}));
  const sibling=add(left,wrap(make({id:"clause.sibling",verb:"JOIN",mode:"coord",effect:"combine"}),{expression:"expr.sibling",composition:{"sub.profiles":[child.expression]}}));
  const peer=add(right,wrap(make({id:"clause.peer",verb:"COUPLE",mode:"bind",effect:"connect"}),{expression:"expr.peer",capabilities:["route"]}));
  const explicit=add(left,wrap(make({id:"clause.explicit",verb:"HALT",mode:"stop",effect:"halt"}),{expression:"expr.explicit",provenance:{origin:"explicit"},lifecycle:{status:"active",strength:1,utility:1}}));
  const link=correspond(left,parent,right,peer,{kind:"capability.trace",shared:["route"],differences:["composition"],strength:.7});
  assert.deepEqual(parent.overlap,[link]);
  assert.deepEqual(peer.overlap,[]);
  assert.notEqual(left.unit,right.unit);
  assert.notEqual(parent.expression,peer.expression);
  assert.notEqual(parent.expression,sibling.expression);
  assert.equal(sibling.composition["sub.profiles"][0],child.expression);
  assert.equal(left.parts[0]["sub.profile"],child.expression);
  assert.ok(left.lenses.find(lens=>lens.lens==="expressions")?.expressions.includes(parent.expression));
  assert.equal(explicit.quarantined,true);
  assert.equal(explicit.lifecycle.status,"dormant");
  assert.ok(left.lenses.find(lens=>lens.lens==="explicit.quarantine")?.expressions.includes(explicit.expression));
  assert.deepEqual(decode(encode(left)),left);
});

test("conditional substitutions use the existing conditional.link without adding a reverse link",()=>{
  const a=profile("conditional.a"),b=profile("conditional.b");
  const from=add(a,wrap(make({id:"a.clause",verb:"LINK",mode:"depend",effect:"route"}),{expression:"a.expression"}));
  const to=add(b,wrap(make({id:"b.clause",verb:"LINK",mode:"depend",effect:"route"}),{expression:"b.expression"}));
  correspond(a,from,b,to,{kind:"conditional.substitution",conditions:["same active scope"],strength:.4});
  assert.equal(a.merges[0].kind,"conditional.link");
  assert.equal(a.merges[0].target,b.unit);
  assert.equal(b.merges.length,0);
  assert.equal(to.overlap.length,0);
});

test("gloss mode builds emerging expressions from seeded structure and leaves unknown tokens pending",async()=>{
  const engine=await Engine.load(undefined,"full");
  const genus=await engine.learn("triangle","a plane figure","dictionary","triangle.gloss");
  const frame=genus.expressions.find(item=>item.clause.verb==="FRAME");
  assert.ok(frame);
  assert.equal(frame.clause.status,"emerging");
  assert.deepEqual(frame.provenance,{origin:"gloss",source:"dictionary",span:"triangle.gloss"});
  assert.deepEqual(frame.clause.evidence,[{source:"dictionary",span:"triangle.gloss",domain:"gloss"}]);
  assert.deepEqual(frame.clause.limits?.cannot.assume,["unrestricted.substitution"]);
  assert.equal(frame.clause.slots[0].unit,engine.aliases.get("figure"));
  for(const word of ["plane","figure"]) {
    const unit=engine.profiles.get(engine.aliases.get(word)!)!;
    assert.equal(unit.repertoire.length,0);
    assert.ok(Object.keys(unit.envelope.demands).some(key=>key.startsWith("pending.gloss:")));
  }
  assert.ok(Object.keys(genus.profile.envelope.demands).every(key=>!key.includes('"')));

  const relation=(await engine.learn("component","part of whole","dictionary","component.gloss")).expressions.find(item=>item.clause.verb==="LINK");
  assert.ok(relation);
  assert.equal(relation.clause.slots.find(slot=>slot.name==="src")?.unit,engine.aliases.get("component"));
  assert.equal(relation.clause.slots.find(slot=>slot.name==="dst")?.unit,engine.aliases.get("whole"));

  const composition=(await engine.learn("mixture","vapor and process","dictionary","mixture.gloss")).expressions.find(item=>item.clause.verb==="JOIN");
  assert.ok(composition);
  assert.equal(composition.clause.slots.find(slot=>slot.name==="left")?.unit,engine.aliases.get("vapor"));
  assert.equal(composition.clause.slots.find(slot=>slot.name==="right")?.unit,engine.aliases.get("process"));

  const negative=(await engine.learn("opposite","not kind","dictionary","opposite.gloss")).expressions.find(item=>item.clause.verb==="FLIP");
  assert.ok(negative);
  assert.equal(negative.clause.polarity,"invert");
  assert.ok(negative.transformations.includes("polarity.invert"));
  const coupled=(await engine.learn("vaporize","it is a vapor","dictionary","vaporize.gloss")).expressions.find(item=>item.clause.verb==="COUPLE");
  assert.ok(coupled);
  assert.ok(coupled.capabilities.includes("process"));
  const iteration=(await engine.learn("iteration","some item","dictionary","iteration.gloss")).expressions.find(item=>item.clause.verb==="REPEAT");
  assert.ok(iteration);
  assert.ok(iteration.transformations.includes("iteration"));
});

test("acquisition resolves cross-document gloss demands with append-only scoped deltas",async()=>{
  const engine=await Engine.load(undefined,"full"),registry=new Demands(),acquirer=new Acquire(engine,registry);
  const triangle=await acquirer.acquire({term:"triangle",gloss:"a plane figure",source:"dictionary",span:"triangle.gloss"});
  const original=triangle.expressions.find(item=>item.clause.verb==="FRAME")!;
  assert.ok(original);
  assert.ok(registry.pending("plane").some(item=>item.dependent===triangle.profile.unit));
  const plane=await acquirer.acquire({term:"plane",gloss:"a surface",source:"dictionary",span:"plane.gloss"});
  const delta=plane.deltas.find(item=>item.term==="plane"&&item.dependent===triangle.profile.unit);
  assert.ok(delta);
  assert.equal(delta.source,"dictionary");
  assert.equal(delta.span,"triangle.gloss");
  assert.deepEqual(delta.revision.invalidated,[1,1]);
  assert.equal(triangle.profile.expressions.find(item=>item.expression===original.expression)?.expression,original.expression);
  assert.equal(registry.pending("plane").length,0);
  const restored=Demands.restore(registry.serialize());
  assert.equal(restored.deltas.length,registry.deltas.length);
  assert.equal(restored.demands.length,registry.demands.length);
});

test("batch acquisition retains rare glosses and checkpoints completed work",async()=>{
  const engine=await Engine.load(undefined,"full"),acquirer=new Acquire(engine);
  const inputs=Array.from({length:50},(item,index)=>({term:`rare${index}`,gloss:"a plane figure",source:"batch",span:`gloss.${index}`}));
  const checkpoints:number[]=[];
  const results=await acquirer.process(inputs,{"on.checkpoint":checkpoint=>{checkpoints.push(checkpoint.state.completed.length);assert.ok(checkpoint.registry.length>0);}});
  assert.equal(results.length,50);
  assert.deepEqual(checkpoints,[50]);
  assert.equal(acquirer.state["dead.letters"].length,0);
  assert.equal(JSON.parse(acquirer.checkpoint()).state.completed.length,50);
});

test("usage lifecycle retains rare definitions through disuse and reactivates them",async()=>{
  const owner=profile("usage.rare","rare"),expression=add(owner,wrap(make({id:"rare.definition",verb:"FRAME",mode:"entity",effect:"bound.span"}),{expression:"rare.definition",provenance:{origin:"gloss",source:"dictionary",span:"rare.gloss"}}));
  const usage=new Usage(),occurrence=(id:string,source:string,span:string)=>({occurrence:id,source,span,token:0,alias:"rare",window:{left:[],right:[],scopes:[]},profile:owner.unit,roles:["referent"],status:"confirmed" as const});
  await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence("occ.rare.1","book.a","sentence.1"),context:"definition",outcome:"confirmed","observed.at":100});
  await usage.sweep(owner,200,{"dormant.after":50});
  assert.equal(expression.lifecycle.status,"dormant");
  assert.ok(owner.expressions.includes(expression));
  const resumed=await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence("occ.rare.2","book.b","sentence.9"),context:"later use",outcome:"held.out.hit","observed.at":300});
  assert.equal(resumed.transition,"reactivate");
  assert.equal(expression.lifecycle.status,"active");
  assert.equal(resumed.summary.prominence,2);
  assert.equal(Usage.restore(usage.serialize()).records.length,2);
});

test("usage frequency affects prominence without deletion and distinct behavior forks beside the original",async()=>{
  const owner=profile("usage.poly","cool"),expression=add(owner,wrap(make({id:"cool.temperature",verb:"FRAME",mode:"state",effect:"bound.span"}),{expression:"cool.temperature",provenance:{origin:"gloss"}}));
  const usage=new Usage(),occurrence=(id:string)=>({occurrence:id,source:"same.book",span:"same.chapter",token:1,alias:"cool",window:{left:[],right:[],scopes:[]},profile:owner.unit,roles:["state"],status:"confirmed" as const});
  for(let index=0;index<8;index++) await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence(`occ.cool.${index}`),context:"same context",outcome:"confirmed","observed.at":100+index});
  assert.equal(usage.summary(expression.expression,200).prominence,8);
  assert.equal(expression.lifecycle.status,"emerging");
  assert.ok(owner.expressions.some(item=>item.expression===expression.expression));
  const fork=await usage.evaluate(owner,{expression:expression.expression,occurrence:{...occurrence("occ.cool.fork"),source:"other.book",span:"different.chapter"},context:"cooling mixture",outcome:"confirmed",behavior:"distinct","distinct.clause":make({id:"cool.evaporative",verb:"COUPLE",mode:"cooling",effect:"bind.state"}),"observed.at":300});
  assert.equal(fork.transition,"fork");
  assert.ok(fork.fork);
  assert.equal(fork.fork.provenance.origin,"usage");
  assert.ok(owner.expressions.some(item=>item.expression===fork.fork?.expression));
  assert.ok(owner.expressions.some(item=>item.expression===expression.expression));
});

test("compatible usage accretes usage provenance sub profiles and sustained negative utility archives recoverably",async()=>{
  const owner=profile("usage.cooling","cooling"),expression=add(owner,wrap(make({id:"cooling.process",verb:"COUPLE",mode:"process",effect:"bind.state"}),{expression:"cooling.process",provenance:{origin:"gloss"}}));
  const usage=new Usage(),occurrence=(id:string,source:string,span:string)=>({occurrence:id,source,span,token:0,alias:"cooling",window:{left:[],right:[],scopes:[]},profile:owner.unit,roles:["process"],status:"confirmed" as const});
  const expanded=await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence("occ.cooling.1","source.a","span.a"),context:"evaporative cooling",outcome:"confirmed",behavior:"compatible","sub.profiles":[{clause:make({id:"evaporative.cooling",verb:"FLIP",mode:"evaporate",effect:"polarity.invert"}),transformations:["evaporation"]}],"observed.at":100});
  assert.equal(expanded.transition,"expand");
  assert.equal(expanded["sub.profiles"][0].provenance.origin,"usage");
  assert.ok(expression.composition["sub.profiles"].includes(expanded["sub.profiles"][0].expression));

  const contested=await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence("occ.cooling.bad","source.bad","span.bad"),context:"contradictory use",outcome:"contradicted",behavior:"distinct","distinct.clause":make({id:"cooling.other",verb:"HALT",mode:"stop",effect:"terminate.flow"}),"observed.at":200});
  assert.equal(contested.expression.lifecycle.status,"contested");
  await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence("occ.cooling.good","source.good","span.good"),context:"positive use",outcome:"confirmed","observed.at":300});
  assert.equal(expression.lifecycle.status,"contested");
  usage.settle(owner,expression.expression,"active","reviewed contextual split");
  assert.equal(expression.lifecycle.status,"active");

  for(let index=0;index<25;index++) await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence(`occ.cooling.negative.${index}`,`negative.${index}`,`span.${index}`),context:"held out",outcome:"held.out.miss","observed.at":400+index});
  assert.equal(expression.lifecycle.status,"archived");
  const recovered=await usage.evaluate(owner,{expression:expression.expression,occurrence:occurrence("occ.cooling.recover","recovery","span.recovery"),context:"recovered",outcome:"confirmed","observed.at":500});
  assert.equal(recovered.transition,"reactivate");
  assert.equal(expression.lifecycle.status,"active");
});

test("morphology learns productive contributions across derivational families and distinguishes polysemous affixes",()=>{
  const morph=new Morph(),evidence=(base:string,derived:string,contribution:string,source:string,span:string,context:string)=>morph.observe({base,derived,contribution,source,span,context,"base.referenced":true});
  assert.equal(evidence("teach","teacher","agent","dict.a","s1","teacher names an agent").accepted,false);
  assert.equal(evidence("read","reader","agent","dict.b","s2","reader names an agent").accepted,true);
  assert.equal(evidence("tall","taller","comparative","dict.c","s3","taller compares degree").accepted,false);
  assert.equal(evidence("small","smaller","comparative","dict.d","s4","smaller compares degree").accepted,true);
  assert.equal(evidence("kind","kindness","quality","dict.a","s5","kindness names a quality").accepted,false);
  assert.equal(evidence("dark","darkness","quality","dict.b","s6","darkness names a quality").accepted,true);
  assert.equal(evidence("kind","unkind","opposite","dict.a","s7","unkind reverses kind").accepted,false);
  assert.equal(evidence("fair","unfair","opposite","dict.b","s8","unfair reverses fair").accepted,true);
  assert.equal(evidence("read","reread","iteration","dict.a","s9","reread repeats reading").accepted,false);
  assert.equal(evidence("code","recode","iteration","dict.b","s10","recode repeats coding").accepted,true);
  assert.equal(evidence("vapor","evaporate","change","dict.a","s11","evaporate changes vapor").accepted,false);
  evidence("vapor","evaporation","event","dict.b","s12","evaporation names the process");
  assert.ok(morph.find("-er","agent")?.productive);
  assert.ok(morph.find("-er","comparative")?.productive);
  assert.notEqual(morph.find("-er","agent")?.id,morph.find("-er","comparative")?.id);
  assert.ok(morph.find("-er","agent")?.contrasts.includes("comparative"));
  const restored=Morph.restore(morph.serialize());
  assert.deepEqual(restored.find("-ness","quality"),morph.find("-ness","quality"));
});

test("morphology rejects substring noise and requires semantic base reference",()=>{
  const morph=new Morph();
  const noise=morph.observe({base:"gas",derived:"madagascar",contribution:"substance",source:"source",span:"span",context:"place name","base.referenced":true});
  assert.equal(noise.accepted,false);
  assert.match(noise.reason,/substring overlap/);
  const ungrounded=morph.observe({base:"teach",derived:"teacher",contribution:"agent",source:"source",span:"span",context:"surface overlap only","base.referenced":false});
  assert.equal(ungrounded.accepted,false);
  assert.match(ungrounded.reason,/semantically reference/);
});

test("composition keeps whole-unit expressions and identities while reusing directional base and affix links",()=>{
  const morph=new Morph();
  const observe=(base:string,derived:string,source:string,span:string)=>morph.observe({base,derived,contribution:"agent",source,span,context:`${derived} refers to an agent`,"base.referenced":true});
  observe("teach","teacher","dict.a","s1");observe("read","reader","dict.b","s2");
  const base=profile("morph.read","read"),affix=profile("morph.er","-er"),word=profile("morph.reader","reader");
  const whole=add(word,wrap(make({id:"reader.whole",verb:"FRAME",mode:"agent",effect:"referent"}),{expression:"reader.whole",capabilities:["agent","reader.specific.property"],provenance:{origin:"gloss"}}));
  const first=morph.compose({base:"read",derived:"reader",contribution:"agent",source:"dict.c",span:"s3",context:"reader agent use","base.referenced":true,word,"base.profile":base,"morpheme.profile":affix,count:4,contexts:2,independent:true,"base.score":.4,"composition.score":.8,threshold:.1});
  assert.equal(first.view,"compositional");
  assert.equal(word.expressions[0].expression,whole.expression);
  assert.ok(whole.capabilities.includes("reader.specific.property"));
  assert.equal(word.unit,"morph.reader");
  assert.deepEqual(word.merges.map(item=>item.target).sort(),[base.unit,affix.unit].sort());
  assert.ok(word.merges.every(item=>item.kind==="conditional.link"));
  assert.equal(base.merges.length,0);assert.equal(affix.merges.length,0);
  assert.ok(word.parts.some(item=>item["sub.profile"]===base.unit));
  assert.ok(word.parts.some(item=>item["sub.profile"]===affix.unit));

  const second=profile("morph.book.reader","reader"),emergent=morph.compose({base:"read",derived:"reader",contribution:"agent",source:"dict.c",span:"s3",context:"reader agent use","base.referenced":true,word:second,"base.profile":base,"morpheme.profile":affix,count:2,contexts:2,independent:true,"base.score":.7,"composition.score":.71,threshold:.1});
  assert.equal(emergent.view,"emergent");
  assert.equal(second.merges.length,0);
  assert.notEqual(second.unit,word.unit);
});
