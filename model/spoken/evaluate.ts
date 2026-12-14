import {base,features,choose,type Policy} from "./features";
import {benchmark} from "../wiki/benchmark";
import {best} from "../mandarin5m/evaluation.json";
import {pathToFileURL} from "node:url";
import corpus from "./corpus.json";
import prior from "../mandarin5m/corpus.json";

const cache=process.argv[2]!;
async function read(path:string,sha:string) {
  const bytes=await Bun.file(path).bytes();
  if(Bun.CryptoHasher.hash("sha256",bytes,"hex")!==sha) throw Error("Unexpected input checksum");
  return new TextDecoder().decode(bytes).trim().split("\n");
}
const data=[...await read(cache+"/spoken.tsv",corpus.sha256),
            ...await read(process.argv[3]+"/evaluation.tsv",prior.evaluation)];
async function collect(split:"dev"|"test",name:string) {
  const subset=data.filter(row=>row.startsWith(split+"\t"+name+":"));
  const file=pathToFileURL(cache+"/"+name+".gz");
  await Bun.write(file,Bun.gzipSync(Buffer.from(subset.join("\n"))));
  const rows=await benchmark(split,base.homophones,file);
  return rows.map(([s,t])=>({
    clean:s===t,
    edits:features(s).map(c=>({...c,hit:s.slice(0,c.start)+c.replacement+s.slice(c.start+1)===t}))
  }));
}
function evaluate(rows:Awaited<ReturnType<typeof collect>>,policy:Policy){
  let clean=0,corrupt=0,flags=0,hits=0,extra=0;
  for(const row of rows){
    const accepted=choose(row.edits,policy);
    if(row.clean){clean++;if(accepted.length)flags++;}
    else {corrupt++;if(accepted.some(c=>c.hit))hits++;extra+=accepted.filter(c=>!c.hit).length;}
  }
  return {clean,corrupt,flags,hits,extra};
}
const baseline={reward:0,penalty:0,threshold:best.threshold};
const domains=["crosswoz","tatoeba"];
const dev=await Promise.all(domains.map(n=>collect("dev",n)));
const before=dev.map(d=>evaluate(d,baseline));
let winner=baseline, gain=0;
for(const reward of [.15,.3,.5,.75,1,1.5,2]){
  for(const penalty of [.3,.6,1,1.5,2,3]){
    for(const threshold of [.45,.55,.65,.75,.85,1,1.2,1.5,2]){
      const policy={reward,penalty,threshold};
      const current=dev.map(d=>evaluate(d,policy));
      if(current.some((r,i)=>r.flags>before[i]!.flags||r.extra>before[i]!.extra||r.hits<before[i]!.hits))continue;
      const score=current.reduce((a,r,i)=>a+(r.hits-before[i]!.hits)/r.corrupt,0);
      if(score>gain){winner=policy;gain=score;}
    }
  }
}
const report={winner,dev:domains.map((name,i)=>({name,before:before[i],after:evaluate(dev[i]!,winner)})),test:[] as object[]};
console.log(JSON.stringify(report));
if(!gain)throw Error("No eligible improvement");
for(const name of [...domains,"globalvoices","wikipedia"]){
  const rows=await collect("test",name);
  report.test.push({name,before:evaluate(rows,baseline),after:evaluate(rows,winner)});
}
console.log(JSON.stringify(report.test));
await Bun.write("results.json",JSON.stringify(report,null,2)+"\n");
