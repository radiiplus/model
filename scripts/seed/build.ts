import { readFile, writeFile } from "node:fs/promises";
import { dot, shape } from "../../src/schema.js";
import { resolve } from "node:path";
import { make, norm } from "../../src/profile.js";
import { Corpus, Entry, Source, Verb } from "../../src/types.js";

type Candidate = { form: string; tags: Map<string, number> };
const CLOSED = new Set(["DET", "PRON", "ADP", "AUX", "CCONJ", "SCONJ", "PART"]);
const OPEN = new Set(["NOUN", "PROPN", "VERB", "ADJ", "ADV"]);
const MINIMUM=3, RATIO=0.01;
const CORE = new Set("the a an this that these those he she it they we i is was are were be has have had do does did in on at of to from by with for and but or not no if then because while although which who what".split(" "));
const BRIDGE = new Set("like round past near left right well still just back down over".split(" "));
const PLURAL = new Set(["these", "those", "they", "we", "us", "them", "both", "all", "many", "few"]);
const POSSESSIVE = new Set("my your his her its our their whose mine yours hers ours theirs".split(" "));
const DEMONSTRATIVE = new Set("this that these those".split(" "));
const NEGATORS = new Set(["not", "n't", "no", "never"]);
const MODALS = new Set("can could will would shall should may might must ought need dare".split(" "));
const MODE: Record<string,string> = { in:"contain", on:"contain", at:"direct", to:"direct", from:"direct", of:"depend", by:"depend", with:"associate", for:"direct", into:"transit", onto:"transit", under:"contain", over:"contain", between:"span", through:"transit", against:"contact", during:"inside", before:"order", after:"order", without:"absence", within:"contain", and:"coord", or:"disj", but:"contrast", nor:"disj", yet:"contrast", if:"condition", because:"depend", although:"concession", unless:"condition", while:"overlap", then:"sequence" };
const prov: Source = { source:"pos.lexicon", span:"type.level.seed" };

function parse(text: string, format: "tsv"|"conllu"): Candidate[] {
  const rows=new Map<string,Map<string,number>>();
  const add=(form:string,tag:string,count=1)=>{
    if(!form || form.startsWith("#") || form==="." || form.includes(" ")) return;
    const key=norm(form);
    const tags=rows.get(key)??new Map<string,number>(); tags.set(tag.toUpperCase(),(tags.get(tag.toUpperCase())??0)+count); rows.set(key,tags);
  };
  if(format==="tsv") {
    for(const line of text.split(/\r?\n/)) { if(!line.trim()||line.trimStart().startsWith("#")) continue; const [form,tag,amount]=line.split("\t"); if(!form||!tag) throw new Error(`Expected FORM<TAB>UPOS[<TAB>COUNT], got: ${line}`); add(form,tag,Number(amount)||1); }
  } else {
    for(const line of text.split(/\r?\n/)) { if(!line||line.startsWith("#")) continue; const cols=line.split("\t"); if(cols.length<4||!/^\d+$/.test(cols[0])) continue; add(cols[1],cols[3]); }
  }
  return [...rows].map(([form,tags])=>({form,tags}));
}
function slot(name:string, roles:string[], required=true) { return {name,roles:roles,required}; }
function clause(form:string, tag:string, verb:Verb, mode:string, effect:string, opts:{polarity?:"assert"|"negate"|"invert"|"suspend"|"neutral"; scope?:{kind:"span"|"block"|"clause"|"stream"|"local";mode:"opens"|"closes"|"inside"|"bridges"|"unbounded";tag?:string}; slots?:ReturnType<typeof slot>[]; attachments?:Array<{side:"left"|"right"|"inner"|"outer";accepts:string[];vetoes:string[]}>; conditions?:string[]; status?:"provisional"|"supported"|"contested"|"archived"; exists?:boolean}={}) {
  const slots=(opts.slots??[]).map(s=>({...s,roles:s.required?s.roles.filter(r=>r!=="any"):s.roles}));
  const attachments=(opts.attachments??[]).map(a=>({...a,accepts:a.accepts.filter(r=>r!=="any")}));
  return make({id:`seed:${form}:${verb}:${mode}:${effect}`,verb,mode,effect,polarity:opts.polarity??"neutral",scope:opts.scope??{kind:"local",mode:"inside"},slots,attachments,conditions:opts.conditions??[],evidence:[prov],status:opts.status??"supported",confidence:0.25,exists:opts.exists??(verb==="POINT"&&slots.every(s=>!s.required))});
}
const att=(side:"left"|"right",accepts:string[],vetoes:string[]=[])=>({side,accepts,vetoes});
function custom(form:string) {
  const C=(verb:Verb,mode:string,effect:string,opts:Parameters<typeof clause>[5]={})=>clause(form,"reviewed-structural-override",verb,mode,effect,opts);
  if(form==="that") return [
    C("FRAME","open","open.bounded.referent",{scope:{kind:"span",mode:"opens",tag:"referent.span"},slots:[slot("right",["modifier","referent.head"])],attachments:[att("right",["modifier","referent.head"],["determiner","copula","process"])],conditions:["right.is.not.verb.or.copula"]}),
    C("POINT","anaphoric","resolve.prior.referent",{scope:{kind:"span",mode:"inside",tag:"referent.span"},slots:[slot("antecedent",["referent.span","proposition"])],attachments:[att("right",["copula","process","clause.end"],["referent.head"])],conditions:["immediately.followed.by.copula.or.process","not.preceded.by.determiner"]}),
    C("LINK","depend","attach.subordinate.clause",{scope:{kind:"clause",mode:"bridges",tag:"sub.clause"},slots:[slot("src",["referent.span","proposition","copula"]),slot("dst",["clause.body","copula","process"])],attachments:[att("left",["referent.head","referent.span","copula"]),att("right",["referent.span","pointer","process","copula"])],conditions:["preceded.by.head.or.predication","left.2.is.determiner.or.frame"]})
  ];
  if(form==="to") return [
    C("FRAME","open","open.unbounded.process.span",{scope:{kind:"span",mode:"opens",tag:"inf.process.span"},slots:[slot("process",["process","copula","modifier"])],attachments:[att("right",["process","copula","modifier"],["determiner"])],conditions:["right.can.act.as.base.process.or.copula"]}),
    C("LINK","direct","bind.directed.target",{scope:{kind:"span",mode:"opens",tag:"goal.span"},slots:[slot("src",["process","referent.span","state"]),slot("dst",["referent.span","pointer"])],attachments:[att("right",["referent.span","pointer"],["infinitive.verb"])],conditions:["right.opens.referent.or.pointer"]})
  ];
  if(form==="for") return [
    C("LINK","depend","attach.purpose.or.recipient",{scope:{kind:"span",mode:"opens",tag:"purpose.span"},slots:[slot("src",["referent.span","process","state"]),slot("dst",["referent.span","pointer","inf.process.span"])],attachments:[att("right",["referent.span","pointer","frame.opener"])],conditions:["targets.entity.or.purpose"]}),
    C("FRAME","open","open.extent.span",{scope:{kind:"span",mode:"opens",tag:"extent.span"},slots:[slot("right",["measure","duration","referent.span"])],attachments:[att("right",["measure","duration","referent.span"])],conditions:["right.is.measure.or.duration"]}),
    C("JOIN","coord","link.explanatory.clause",{scope:{kind:"clause",mode:"bridges",tag:"causal.clause"},slots:[slot("left",["clause"]),slot("right",["clause"])],attachments:[att("left",["clause.end","punctuation"]),att("right",["pointer","referent.span"])],conditions:["right.begins.full.predication"]})
  ];
  if(form==="as") return [
    C("LINK","modify","bind.role.or.comparison",{scope:{kind:"span",mode:"opens",tag:"role.span"},slots:[slot("src",["referent.span","process","pointer"]),slot("dst",["referent.span","modifier","state"])],attachments:[att("right",["referent.span","modifier","frame.opener"])],conditions:["assigns.role.or.likeness"]}),
    C("FRAME","open","open.accompanying.clause",{scope:{kind:"clause",mode:"opens",tag:"sub.clause"},slots:[slot("condition.or.time",["clause.body"])],attachments:[att("right",["referent.span","pointer","frame.opener"])],conditions:["followed.by.subject.and.predicate"]})
  ];
  if(form==="like") return [
    C("LINK","modify","project.likeness.relation",{scope:{kind:"span",mode:"opens",tag:"likeness.span"},slots:[slot("src",["referent.span","process","pointer"]),slot("dst",["referent.span","pointer","frame.opener"])],attachments:[att("right",["referent.span","pointer","frame.opener"])],conditions:["maps.likeness.without.verb.inflection"],status:"supported"}),
    C("COUPLE","copula","couple.preference.state",{scope:{kind:"clause",mode:"inside",tag:"predication"},slots:[slot("subject",["referent.span","pointer"]),slot("object",["referent.span","inf.process.span"])],attachments:[att("left",["referent.span","pointer"]),att("right",["referent.span","inf.process.span"])],conditions:["left.is.subject.and.no.aux.precedes"],status:"provisional"})
  ];
  if(form==="there") return [
    C("FRAME","open","introduce.expletive.subject.slot",{scope:{kind:"clause",mode:"opens",tag:"existential.clause"},slots:[slot("copula",["copula"]),slot("introduced.referent",["referent.span","frame.opener"])],attachments:[att("right",["copula"],["referent.head"])],conditions:["immediately.followed.by.copula.and.indefinite.or.new.span"]}),
    C("POINT","anaphoric","point.to.place.or.position",{scope:{kind:"span",mode:"inside",tag:"locative.span"},slots:[slot("location.target",["referent.span","link.dst","clause.end"])],attachments:[att("left",["link","process","clause.start"],["determiner"])],conditions:["followed.by.copula.or.boundary.not.introducing.new.entity"]})
  ];
  if(form==="have"||form==="has"||form==="had") return [
    C("COUPLE","assign","bind.possession.relation",{scope:{kind:"clause",mode:"inside",tag:"possession.state"},slots:[slot("holder",["referent.span","pointer","frame.opener","existential.clause"]),slot("possessed",["referent.span","frame.opener","modifier"])],attachments:[att("left",["referent.span","pointer","frame.opener","existential.clause"]),att("right",["frame.opener","modifier","referent.span"],["inf.process.span"])],conditions:["right.opens.referent.without.past.participle.lock"]}),
    C("COUPLE","aux","mark.completed.process.state",{scope:{kind:"clause",mode:"inside",tag:"completed.aspect"},slots:[slot("agent",["referent.span","pointer","frame.opener","existential.clause"]),slot("process",["process"])],attachments:[att("left",["referent.span","pointer","frame.opener","existential.clause"]),att("right",["process","flip"])],conditions:["right.is.participial.process.or.negation"]})
  ];
  return [];
}
function entry(form:string,tags:Set<string>) {
  const special=custom(form); if(special.length) return special;
  const clauses:ReturnType<typeof clause>[]=[];
  if(tags.has("DET")) {
    clauses.push(clause(form,"DET","FRAME","open","bound.referent",{scope:{kind:"span",mode:"opens",tag:"referent.span"},slots:[slot("right",["referent.head","modifier","any"])],attachments:[{side:"right",accepts:["referent.head","modifier","any"],vetoes:["determiner"]}]}));
    if(DEMONSTRATIVE.has(form)) clauses.push(clause(form,"DET","POINT","deictic","defer.target",{scope:{kind:"local",mode:"inside"},slots:[slot("target",["referent","any"],false)]}));
    if(["all","some","any","each","every","both","neither","few","many","no","either","several","enough"].includes(form)) clauses.push(clause(form,"DET","REPEAT","quantify","scope.members",{scope:{kind:"span",mode:"opens",tag:"quantified.span"},slots:[slot("right",["referent.head","any"])],polarity:form==="no"?"negate":"neutral"}));
  }
  if(tags.has("PRON")) {
    if(POSSESSIVE.has(form)) clauses.push(clause(form,"PRON","FRAME","possessive","open.referent",{scope:{kind:"span",mode:"opens",tag:"referent.span"},slots:[slot("right",["referent.head","any"])]}));
    else clauses.push(clause(form,"PRON","POINT",["who","whom","whose","which","that","what"].includes(form)?"bound":"anaphoric","defer.target",{scope:{kind:"local",mode:"inside"},slots:[slot("right",["process","state","any"],false)]}));
    if(["who","whom","whose","which","that"].includes(form)) clauses.push(clause(form,"PRON","FRAME","relative","open.sub.clause",{scope:{kind:"clause",mode:"bridges",tag:"sub.clause"},slots:[slot("left",["referent.span","any"]),slot("right",["process","any"])]}));
  }
  if(tags.has("ADP")) clauses.push(clause(form,"ADP","LINK",MODE[form]??"relation","relate.ordered",{scope:{kind:"local",mode:"bridges"},slots:[slot("src",["referent","process","any"]),slot("dst",["referent.span","referent","any"])],attachments:[{side:"right",accepts:["referent.span","referent","any"],vetoes:[]}]}));
  if(tags.has("AUX")) { const copula=["be","am","is","are","was","were","been","being"].includes(form); clauses.push(clause(form,"AUX","COUPLE",MODALS.has(form)?"modal":(copula?"copula":"auxiliary"),"bind.process.or.state",{polarity:MODALS.has(form)?"suspend":"neutral",slots:[slot("left",["referent.span","point","participant",...(copula?["process"]:[])]),slot("right",["state","process","flip",...(copula?["frame.opener"]:[])])]})); }
  if(tags.has("CCONJ")) clauses.push(clause(form,"CCONJ","JOIN",MODE[form]??"coord","combine.participants",{polarity:form==="nor"?"negate":"neutral",slots:[slot("left",["participant","state","process","any"]),slot("right",["participant","state","process","any"])]}));
  if(tags.has("SCONJ")) { clauses.push(clause(form,"SCONJ","FRAME","dependent.clause","open.dependent.clause",{scope:{kind:"clause",mode:"opens",tag:"cond.clause"},slots:[slot("right",["clause","process","any"])]})); clauses.push(clause(form,"SCONJ","LINK",MODE[form]??"depend","link.dependent.clause",{scope:{kind:"clause",mode:"bridges",tag:"dependency"},slots:[slot("src",["clause","any"]),slot("dst",["clause","any"])]})); }
  if(tags.has("PART")) {
    if(NEGATORS.has(form)) clauses.push(clause(form,"PART","FLIP","negate","invert.polarity",{polarity:"negate",slots:[slot("right",["couple","modal","process","any"])]}));
    else if(form==="to") { clauses.push(clause(form,"PART","FRAME","infinitive","open.infinitive.span",{scope:{kind:"clause",mode:"opens",tag:"inf.span"},slots:[slot("right",["process","any"])]})); clauses.push(clause(form,"PART","LINK","direct","link.target",{scope:{kind:"local",mode:"bridges"},slots:[slot("src",["process","any"]),slot("dst",["referent.span","referent","any"])]})); }
    else clauses.push(clause(form,"PART","LINK","particle","link.process",{scope:{kind:"local",mode:"inside"},slots:[slot("left",["process","any"]),slot("right",["referent","any"],false)]}));
  }
  return clauses;
}

export function build(text:string, format:"tsv"|"conllu", name:string) {
  const entries:Record<string,Entry>={}, rejected:Record<string,{tags:string[];counts:Record<string,number>;reasons:string[]}>= {}, collisions:Record<string,{"closed.tags":Record<string,number>;"ignored.open.tags":Record<string,number>;"filtered.rare.closed.tags":Record<string,number>}>= {}, accepted=new Set<string>();
  for(const {form,tags} of parse(text,format)) {
    const set=new Set(tags.keys()); const reasons:string[]=[];
    const override=(form==="like"&&set.has("ADP"))||(form==="there"&&set.has("ADV"));
    if(BRIDGE.has(form)&&!override) reasons.push("bridge.or.dual.class.review");
    const counts=Object.fromEntries([...tags].filter(([t])=>CLOSED.has(t))) as Record<string,number>;
    const peak=Math.max(0,...Object.values(counts)),threshold=format==="conllu"?Math.max(MINIMUM,Math.ceil(peak*RATIO)):1;
    const kept=new Set(Object.entries(counts).filter(([,count])=>count>=threshold).map(([tag])=>tag));
    const rare=Object.fromEntries(Object.entries(counts).filter(([,count])=>count<threshold));
    if(!kept.size&&!(form==="there"&&set.has("ADV"))) reasons.push("no.recurring.closed.class.tag");
    if(reasons.length) { rejected[form]={tags:[...set].sort(),counts:Object.fromEntries(tags),reasons}; continue; }
    const pos=kept; if(!pos.size&&form==="there"&&set.has("ADV")) pos.add("ADV"); if(!pos.size) continue;
    const clauses=entry(form,pos); if(!clauses.length) { rejected[form]={tags:[...set].sort(),counts:Object.fromEntries(tags),reasons:["no.structural.mapping"]}; continue; }
    entries[form]={tier:CORE.has(form)?"0A":"0B",aliases:[form],clauses}; for(const t of pos) accepted.add(t);
    const open=Object.fromEntries([...tags].filter(([t])=>OPEN.has(t)));
    if(Object.keys(open).length||Object.keys(rare).length) collisions[form]={"closed.tags":Object.fromEntries(values(pos,counts)),"ignored.open.tags":open,"filtered.rare.closed.tags":rare};
  }
  const seed:Corpus={schema:1,source:{name:name,format},entries};
  return {seed,review:{source:name,format,"tag.frequency.filter":{"minimum.count":MINIMUM,"minimum.ratio.of.form.peak":RATIO},counts:{"candidate.forms":Object.keys(entries).length+Object.keys(rejected).length,"seeded.forms":Object.keys(entries).length,"rejected.forms":Object.keys(rejected).length,"tier.0A":Object.values(entries).filter(e=>e.tier==="0A").length,"tier.0B":Object.values(entries).filter(e=>e.tier==="0B").length,"forms.with.ignored.tag.collisions":Object.keys(collisions).length},"accepted.upos":[...accepted].sort(),"reviewed.structural.overrides":Object.entries(entries).filter(([f])=>["like","there"].includes(f)).map(([form])=>({form,rule:"guarded structural profile; open-class interpretations are excluded from clauses"})),"open.tag.collisions":collisions,rejected}};
}

function values(kept:Set<string>,all:Record<string,number>) { return Object.entries(all).filter(([tag])=>kept.has(tag)); }

async function main() {
  const args=process.argv.slice(2); const get=(flag:string, fallback?:string)=>{const i=args.indexOf(flag);return i<0?fallback:args[i+1];};
  const input=get("--input"), format=(get("--format","tsv") as "tsv"|"conllu"), source=get("--source","unspecified POS-tagged source");
  if(!input||!['tsv','conllu'].includes(format)) throw new Error("Usage: npm run seed -- --input FILE [--format tsv|conllu] [--source NAME] [--out FILE] [--review FILE]");
  const built=build(await readFile(resolve(input),"utf8"),format,source!);
  const target=get("--out"),review=get("--review");
  if(target||review){
    const path=resolve(target??"seed.json"),report=resolve(review??"review.json");
    await writeFile(path,JSON.stringify(dot(built.seed),null,2)+"\n");
    await writeFile(report,JSON.stringify(dot(built.review),null,2)+"\n");
    console.log(JSON.stringify({output:path,review:report,counts:built.review.counts},null,2));
    return;
  }
  const file=resolve("fixtures/data.json"),bundle=shape(JSON.parse(await readFile(file,"utf8")));
  bundle.base.full=built.seed;bundle.base.review=built.review;
  await writeFile(file,JSON.stringify(dot(bundle),null,2)+"\n");
  console.log(JSON.stringify({output:file,counts:built.review.counts},null,2));
}
if(process.argv[1]?.endsWith("build.ts")) main().catch(error=>{console.error(error);process.exitCode=1;});
