import { readWikiModel } from "../../src/core/wiki-context";
import { reviewThreshold } from "../../src/core/review-confidence";
import { benchmark } from "../wiki/benchmark";
import { candidates, combine } from "./combine";
import { pathToFileURL } from "node:url";

const base = readWikiModel(await Bun.file("../../src/data/wiki-context.bin").arrayBuffer());
const fresh = readWikiModel(await Bun.file("context-5m.bin").arrayBuffer());
const sources = ["tatoeba","globalvoices","wikinews","wikipedia"];
const data = (await Bun.file(process.argv[2]!).text()).trim().split("\n");
async function collect(split:"dev"|"test") {
  const result = [];
  for (const name of sources) {
    const subset = data.filter(row=>row.startsWith(split+"\t"+name+":"));
    if (!subset.length) continue;
    const file = pathToFileURL(process.argv[2]+"."+name+".gz");
    await Bun.write(file,Bun.gzipSync(Buffer.from(subset.join("\n"))));
    const rows = await benchmark(split,base.homophones,file);
    const cases = rows.map(([s,t])=>({
      clean:s===t,
      edits:candidates(s,base,fresh).map(c=>({
        start:c.start,scores:c.scores,hit:s.slice(0,c.start)+c.replacement+s.slice(c.start+1)===t
      }))
    }));
    result.push({name,cases});
  }
  return result;
}
type SetOfCases = Awaited<ReturnType<typeof collect>>;
function evaluate(data:SetOfCases,weight:number,threshold:number) {
  return Object.fromEntries(data.map(({name,cases})=>{
    let clean=0, corrupt=0, flags=0, hits=0, extra=0;
    for (const row of cases) {
      const accepted = row.edits.filter(c=>combine(c.scores,weight)>=threshold)
        .sort((a,b)=>a.start-b.start||combine(b.scores,weight)-combine(a.scores,weight))
        .filter((c,i,all)=>!i||all[i-1]!.start!==c.start);
      if (row.clean) {clean++;if(accepted.length) flags++;}
      else {corrupt++;if(accepted.some(c=>c.hit))hits++;extra+=accepted.filter(c=>!c.hit).length;}
    }
    return [name,{clean,corrupt,flags,hits,extra}];
  }));
}
function total(report:ReturnType<typeof evaluate>) {
  return Object.values(report).reduce((s,r)=>({hits:s.hits+r.hits,flags:s.flags+r.flags,extra:s.extra+r.extra}),{hits:0,flags:0,extra:0});
}
const dev=await collect("dev");
const before=total(evaluate(dev,0,reviewThreshold));
let best={weight:0,threshold:reviewThreshold,...before};
for (const w of [.15,.3,.45,.6,.75,.9,1]) {
  for(let i=0;i<=50;i++){
    const t=i/20;
    const r=total(evaluate(dev,w,t));
    if(r.flags<=before.flags && r.extra<=before.extra && r.hits>best.hits) best={weight:w,threshold:t,...r};
  }
}
console.log({before,best});
function summary(data:SetOfCases) {
  return {baseline:evaluate(data,0,reviewThreshold),standalone:evaluate(data,1,reviewThreshold),
    combined:evaluate(data,best.weight,best.threshold)};
}
const test=await collect("test");
const report={best,dev:summary(dev),test:summary(test)};
console.log(total(report.test.baseline),total(report.test.combined));
await Bun.write("evaluation.json",JSON.stringify(report,null,2)+"\n");
