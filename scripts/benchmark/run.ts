import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { make, profile } from "../../src/profile.js";
import { align, check } from "../../src/v02/operations.js";
import { Run, Registry } from "../../src/v02/identity.js";
import type { Corpus } from "../../src/types.js";

type Example={op:string;left:string;right:string;context:string};
type BenchData={a:{training:Example[];test:Example[]};b:{profiles:Array<{domain:string;mode:string;effect:string;scope:string;left:string;right:string}>;adversarial:Array<{domain:string;mode:string;effect:string;scope:string;left:string;right:string}>};c:{"same.alias.roles":string[];"scope.pair":string[];"veto.pair":string[]}};
const root=resolve(".");
const bundle=JSON.parse(await readFile(resolve(root,"fixtures/data.json"),"utf8"));
const data=bundle.v02.benchmark.data as BenchData;
const train=bundle.v02.train as Corpus;
const seededAnd=train.entries.and?.clauses.some(c=>c.verb==="JOIN")??false;
function compositionAccuracy(mode:"seeded"|"blind") {
  const learned=new Map<string,number>();
  for(const item of data.a.training)learned.set(item.op,(learned.get(item.op)??0)+1);
  let correct=0;
  for(const item of data.a.test){
    const predicts=mode==="seeded"?seededAnd&&item.op==="and":(learned.get(item.op)??0)>=2;
    if(predicts&&item.left&&item.right)correct++;
  }
  return {correct,total:data.a.test.length,accuracy:correct/data.a.test.length,"independent.support.examples.used":mode==="seeded"?0:2};
}
function domainClause(x:{mode:string;effect:string;scope:string;left:string;right:string},id:string) {
  return make({id,verb:"JOIN",mode:x.mode,effect:x.effect,scope:{kind:"span",mode:"inside",tag:x.scope},slots:[{name:"left",roles:[x.left],required:true},{name:"right",roles:[x.right],required:true}]});
}
const families={"boolean.conjunction":"join","interlock.combine":"join","dyad.join":"join"};
const roles={"truth.value":"participant",signal:"participant",tone:"participant"};
const scopeMap={"boolean.pair":"paired","sensor.pair":"paired","musical.pair":"paired"};
const candidates=data.b.profiles.map((p,i)=>domainClause(p,`b${i}`));
let expected=0,found=0,proposed=0,correctProposed=0;
for(let i=0;i<candidates.length;i++)for(let j=i+1;j<candidates.length;j++){
  expected++;
  const a=data.b.profiles[i],b=data.b.profiles[j];
  const result=align(candidates[i],candidates[j],{effects:families,roles,scopes:scopeMap});
  proposed++; if(result.aligned){found++; if(a.mode===b.mode)correctProposed++;}
}
let falseMerges=0,adversarialAttempts=0;
for(const source of data.b.profiles)for(const target of data.b.adversarial){
  adversarialAttempts++;
  const result=align(domainClause(source,"src"),domainClause(target,"adv"),{effects:families,roles,scopes:scopeMap});
  if(result.aligned)falseMerges++;
}
const scopeLeft=make({verb:"LINK",mode:"direct",effect:"route",scope:{kind:"span",mode:"opens",tag:"left"}});
const scopeRight=make({verb:"LINK",mode:"direct",effect:"route",scope:{kind:"clause",mode:"closes",tag:"right"}});
adversarialAttempts++;
if(align(scopeLeft,scopeRight).aligned)falseMerges++;
const identity=new Registry();
const occ1=identity.observe({alias:"bank",source:"a",span:"1",token:0,roles:["referent"]});
const occ2=identity.observe({alias:"bank",source:"a",span:"2",token:1,roles:["referent"]});
const occ3=identity.observe({alias:"bank",source:"b",span:"3",token:2,roles:["process"]});
const identityReuse=occ1.profile===occ2.profile?1:0;
const forkAccuracy=occ3.profile!==occ1.profile?1:0;
const run=new Run();
for(let i=0;i<3;i++)run.record({occurrence:`bench.${i}`,source:"bench",span:"seq",token:i,alias:`t${i}`,window:{left:[],right:[],scopes:[]},profile:"sp.1",roles:[],status:"candidate"},{scopes:[],provisional:{},dependents:i===0?[1,2]:[]});
const revision=run.revise(2,"synthetic later veto",["sp.2"]);
const revisionRecovery=revision.invalidated[0]===0&&revision.invalidated[1]===2?1:0;
const vetoClause=make({verb:"LINK",mode:"direct",effect:"route",attachments:[{side:"right",accepts:["referent"],vetoes:["process"]}]});
const vetoDetected=check(vetoClause,{side:"right",roles:["process"]}).compatible?0:1;
const commonMetrics={
  "cross.domain.alignment.recall":expected?found/expected:1,
  "cross.domain.alignment.precision":(proposed+adversarialAttempts)?correctProposed/(proposed+adversarialAttempts):1,
  "adversarial.false.merge.rate":adversarialAttempts?falseMerges/adversarialAttempts:0,
  "compatible.occurrence.profile.reuse.rate":identityReuse,
  "incompatible.role.fork.accuracy":forkAccuracy,
  "dependency.revision.recovery":revisionRecovery,
  "hard.veto.detection": vetoDetected,
};
const report={benchmark:"UEP v0.2 controlled synthetic benchmark","source.split":{seed:"UD English EWT train only","train.seed.forms":Object.keys(train.entries).length,"seeded.join.present":seededAnd,"dev.and.test.used.for.tuning":false,"external.evaluation":false},"dataset.names":["synthetic structural composition","cross-domain JOIN isomorphism","adversarial lookalikes and scope contradictions"],runs:{seeded:{metrics:{...commonMetrics,"synthetic.composition.accuracy":compositionAccuracy("seeded")}},blind:{metrics:{...commonMetrics,"synthetic.composition.accuracy":compositionAccuracy("blind")}}},"raw.counts":{"cross.domain.expected.pairs":expected,"cross.domain.aligned.pairs":found,"adversarial.pairs":adversarialAttempts,"adversarial.false.merges":falseMerges,"revision.invalidated.step.range":revision.invalidated},interpretation:"Synthetic harness validation only. Seeded UEP starts with the train-only EWT JOIN clause; Blind UEP starts from no lexical profiles and requires two independent composition observations. Curated structural labels mean these numbers do not establish generalization to natural language or external domains."};
bundle.v02.benchmark.result=report;
const out=resolve(process.argv[2]??"fixtures/data.json");
await writeFile(out,JSON.stringify(bundle,null,2)+"\n");
console.log(JSON.stringify({output:out,...report},null,2));
