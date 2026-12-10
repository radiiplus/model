import test from "node:test";
import assert from "node:assert/strict";
import { Engine } from "../../src/runner.js";
import { interpret, coverage } from "../../src/document.js";

const marked=(text:string)=>`*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n\n${text}\n\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***`;

test("document interpreter builds text-free sentence, paragraph and document expression structure with frame events",async()=>{
  const engine=await Engine.load(undefined,"full"),text=marked("The lamp is in room. The lamp is near room.");
  const known=coverage(engine,text);
  const doc=await interpret(engine,"control.1","held.out.test",text,{"batch.size":1,retries:2});
  assert.equal(doc.paragraphs.length,1);
  assert.equal(doc.paragraphs[0].sentences.length,2);
  assert.equal(doc.totals.tokens>0,true);
  assert.equal(doc.checkpoint["completed.paragraphs"],1);
  assert.equal(doc.checkpoint["dead.letters"].length,0);
  assert.equal(known.total,doc.totals.tokens);
  assert.ok(doc.paragraphs[0].sentences.some(row=>row["expression.occurrences"].length>0));
  assert.equal(JSON.stringify(doc).includes("The lamp"),false);
  assert.ok(Object.keys(doc).includes("clause.registry"));
});

test("coverage uses the initial engine lexicon and normalized surface forms",async()=>{
  const engine=await Engine.load(undefined,"full"),before=coverage(engine,marked("THE lamp, is unknownform."));
  assert.equal(before.total,4);
  assert.ok(before.covered>=2);
  engine.get("unknownform");
  assert.equal(coverage(engine,marked("unknownform.")).rate,1);
});
