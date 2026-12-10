import test from "node:test";
import assert from "node:assert/strict";
import { Morph } from "../../src/morph.js";
import { profile } from "../../src/profile.js";
import { Executor } from "../../src/compute.js";

function evidence(base:string,derived:string,contribution:string,context:string,grounded=true){return {base,derived,contribution,context,source:`morph.${context}`,span:context,"base.referenced":grounded};}

test("learns reusable contributions from recurrent grounded families and separates homographic -er senses",()=>{
  const registry=new Morph();
  assert.equal(registry.observe(evidence("teach","teacher","agent","teaching people")).accepted,false);
  assert.equal(registry.observe(evidence("read","reader","agent","reading books")).accepted,true);
  assert.equal(registry.observe(evidence("tall","taller","comparative","height comparison")).accepted,false);
  assert.equal(registry.observe(evidence("small","smaller","comparative","size comparison")).accepted,true);
  const agent=registry.find("-er","agent"),comparative=registry.find("-er","comparative");
  assert.equal(agent?.productive,true);
  assert.equal(comparative?.productive,true);
  assert.deepEqual(agent?.contrasts,["comparative"]);
  assert.deepEqual(comparative?.contrasts,["agent"]);
});

test("discovers prefix, suffix and stemmed family contributions while rejecting substring noise",()=>{
  const registry=new Morph();
  registry.observe(evidence("read","reread","repeat","read again"));
  const repeat=registry.observe(evidence("redo","reredo","repeat","do again"));
  assert.equal(repeat.hypothesis.affix,"^re");
  assert.equal(repeat.accepted,true);
  registry.observe(evidence("kind","kindness","state","being kind"));
  const kindness=registry.observe(evidence("sad","sadness","state","being sad"));
  assert.equal(kindness.hypothesis.affix,"-ness");
  registry.observe(evidence("kind","unkind","negation","not kind"));
  const unkind=registry.observe(evidence("fair","unfair","negation","not fair"));
  assert.equal(unkind.hypothesis.affix,"^un");
  assert.equal(unkind.accepted,true);
  registry.observe(evidence("active","activate","process","make active"));
  registry.observe(evidence("motive","motivate","process","give motive"));
  const vapor=registry.observe(evidence("vapor","evaporate","process","vapor changes to gas"));
  assert.equal(vapor.accepted,true);
  assert.equal(vapor.hypothesis.affix,"-ate");
  registry.observe(evidence("educate","education","process noun","the act of educating"));
  registry.observe(evidence("create","creation","process noun","the act of creating"));
  const evaporation=registry.observe(evidence("evaporate","evaporation","process noun","the process of evaporating"));
  assert.equal(evaporation.hypothesis.affix,"-ion");
  assert.equal(evaporation.accepted,true);
  const noise=registry.observe(evidence("gas","madagascar","unrelated","place name",true));
  assert.equal(noise.accepted,false);
  assert.match(noise.reason,/substring overlap/);
  const ungrounded=registry.observe(evidence("kind","unkind","negation","unsupported context",false));
  assert.equal(ungrounded.accepted,false);
  assert.match(ungrounded.reason,/semantically reference/);
});

test("composition requires split gain, keeps whole identity and adds only directional conditional links",()=>{
  const registry=new Morph();
  registry.observe(evidence("teach","teacher","agent","teaching people"));
  registry.observe(evidence("read","reader","agent","reading books"));
  const whole=profile("word.teacher","teacher"),base=profile("word.teach","teach"),morpheme=registry.part("-er","agent");
  const result=registry.compose({...evidence("teach","teacher","agent","teaching people"),word:whole,"base.profile":base,"morpheme.profile":morpheme,count:4,contexts:3,independent:true,"base.score":.5,"composition.score":.8,threshold:.05});
  assert.equal(result.view,"compositional");
  assert.equal(whole.unit,"word.teacher");
  assert.deepEqual(whole.aliases,["teacher"]);
  assert.deepEqual(whole.merges.map(link=>link.target).sort(),[base.unit,morpheme.unit].sort());
  assert.equal(base.merges.length,0);
  assert.equal(morpheme.merges.length,0);
  assert.equal(whole.parts.length,2);

  const emergent=profile("word.reader","reader"),read=profile("word.read","read"),affix=registry.part("-er","agent");
  const blocked=registry.compose({...evidence("read","reader","agent","reading books"),word:emergent,"base.profile":read,"morpheme.profile":affix,count:2,contexts:2,independent:true,"base.score":.6,"composition.score":.61,threshold:.05});
  assert.equal(blocked.view,"emergent");
  assert.equal(emergent.parts.length,0);
  assert.equal(emergent.merges.length,0);
  assert.equal(affix,morpheme);
});

test("GPU morphology batches evidence, matches CPU productivity, and commits only after parity",async()=>{
  const gpu=new Executor({"execution.mode":"auto"}),morph=new Morph(gpu),cpu=new Morph();
  const proofs=[
    evidence("teach","teacher","agent","teaching people"),
    evidence("read","reader","agent","reading books"),
    evidence("tall","taller","comparative","height comparison"),
    evidence("small","smaller","comparative","size comparison"),
  ];
  const batch=await morph.observeGpuBatch(proofs);
  for(const proof of proofs)cpu.observe(proof);
  assert.equal(batch.parity,true);
  assert.equal(batch.verdicts.length,proofs.length);
  assert.ok(batch.verdicts.every(item=>item.parity));
  assert.equal(batch.verdicts[0].verdict.accepted,true);
  assert.equal(batch.verdicts[2].verdict.accepted,true);
  assert.deepEqual([...morph.hypotheses].sort(([a],[b])=>a.localeCompare(b)),[...cpu.hypotheses].sort(([a],[b])=>a.localeCompare(b)));
  assert.ok(["python.gpu.ipc","cpu"].includes(batch.backend));
  await gpu.close();
});
