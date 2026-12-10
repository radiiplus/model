import test from "node:test";
import assert from "node:assert/strict";
import { Executor } from "../../src/compute.js";

test("byte-batched coverage executor returns exact normalized counts on the CPU fallback",async()=>{
  const executor=new Executor({"execution.mode":"prefer.cpu","batch.bytes":4096});
  const tokens=Array.from({length:1000},(item,index)=>index%4===0?"THE":index%4===1?"word,":index%4===2?"unknown":".");
  const result=await executor.coverage(tokens,new Set(["the","word"]));
  assert.equal(result.backend,"cpu");
  assert.equal(result.covered,500);
  assert.equal(result.total,1000);
  assert.ok(result.batches>1);
  assert.equal(result.bytes,12000);
});

test("automatic coverage uses an available GPU worker and matches normalized CPU counts",async()=>{
  const executor=new Executor({"execution.mode":"auto","batch.bytes":4096});
  const result=await executor.coverage(["A","unknown","a!"],["a","a!"]);
  assert.equal(result.covered,2);
  assert.equal(result.total,3);
  assert.ok(["webgpu","python.gpu.ipc","cpu"].includes(result.backend));
  await executor.close();
});

test("GPU-required mode fails clearly when both GPU paths are unavailable",async()=>{
  const gpu=(globalThis as unknown as {navigator?:{gpu?:unknown}}).navigator?.gpu;
  if(gpu)return;
  const executor=new Executor({"execution.mode":"require.gpu","python.exe":"uep-missing-python"});
  await assert.rejects(executor.coverage(["a"],["a"]),/GPU coverage failed/);
  await executor.close();
});
