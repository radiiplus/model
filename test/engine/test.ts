import test from "node:test";
import assert from "node:assert/strict";
import { Engine, canon, profile, make, bridge, merge, split, facet } from "../../src/index.js";

test("seed scaffolding remains profiled and unknown units receive opaque IDs and affordances", async()=>{
  const e=await Engine.load(); const events=e.ingest("the small lamp is here","s","span1");
  assert.ok(events.some(x=>x.kind==="opens.frame"));
  const the=e.profiles.get(e.aliases.get("the")!)!; assert.equal(the.repertoire[0].verb,"FRAME");
  const lamp=e.profiles.get(e.aliases.get("lamp")!)!; assert.match(lamp.unit,/^u.\d+$/); assert.ok(lamp.envelope.offers.length);
  assert.ok(e.profiles.size > 0);
});

test("canonical signs normalize unordered slots",()=>{
  const a=make({verb:"JOIN",mode:"coord",effect:"combine",slots:[{name:"right",roles:["b","a"],required:true},{name:"left",roles:["any"],required:true}]});
  const b=make({verb:"JOIN",mode:"coord",effect:"combine",slots:[{name:"left",roles:["any"],required:true},{name:"right",roles:["a","b"],required:true}]});
  assert.equal(canon(a).signature,canon(b).signature);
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
