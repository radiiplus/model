import test from "node:test";
import assert from "node:assert/strict";
import { Executor } from "../../src/compute.js";
import { gpu, merge } from "../../src/operations.js";
import { make, profile } from "../../src/profile.js";

function pair(effect="combine"){
  const left=profile("merge.left"),right=profile("merge.right"),clause=make({id:"clause.left",verb:"JOIN",mode:"seq",effect,scope:{kind:"local",mode:"inside",tag:"scope"},slots:[{name:"left",roles:["entity"],required:true}],evidence:[{source:"source.left",span:"span.left"}]});
  const other=structuredClone(clause);other.id="clause.right";other.evidence=[{source:"source.right",span:"span.right"}];
  left.repertoire.push(clause);right.repertoire.push(other);return {left,right};
}

test("GPU merge gates a batched pair table with exact CPU compatibility parity",async()=>{
  const cpu=pair(),one=pair(),reference=merge(cpu.left,cpu.right,"scope"),executor=new Executor({"execution.mode":"auto"});
  const result=await gpu.merge(one.left,one.right,"scope",executor);
  assert.equal(result.kind,reference.kind);
  assert.equal(result.parity,true);
  assert.ok(["python.gpu.ipc","cpu"].includes(result.backend));
  assert.deepEqual(result.shared,reference.shared);
  assert.deepEqual(one.left.repertoire.at(-1)?.evidence,cpu.left.repertoire.at(-1)?.evidence);
  await executor.close();
});

test("GPU merge uses the same veto decision as CPU and keeps the requested scope",async()=>{
  const cpu=pair("combine"),one=pair("combine");
  cpu.right.repertoire[0].effect="different";one.right.repertoire[0].effect="different";
  const reference=merge(cpu.left,cpu.right,"scope"),executor=new Executor({"execution.mode":"auto"});
  const result=await gpu.merge(one.left,one.right,"scope",executor);
  assert.equal(result.kind,reference.kind);
  assert.equal(result.parity,true);
  assert.deepEqual(one.left.repertoire.map(item=>item.id),cpu.left.repertoire.map(item=>item.id));
  await executor.close();
});
