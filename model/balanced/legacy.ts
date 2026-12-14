// Keep prior benchmark order and generator intact. Use a fixed prefix for each source.
import {benchmark} from "../wiki/benchmark";
import {base} from "../spoken/features";
import {extract} from "./extract";
import {pathToFileURL} from "node:url";
const [cache,old,talk]=process.argv.slice(2);
const output=Bun.file(cache+"/legacy.jsonl").writer();
for(const domain of ["tatoeba","crosswoz","globalvoices","wikipedia"]){
  const text=await Bun.file(domain==="crosswoz"?talk+"/spoken.tsv":old+"/evaluation.tsv").text();
  const subset=text.split("\n").filter(s=>s.startsWith("test\t"+domain+":")).slice(0,750);
  const file=pathToFileURL(cache+"/legacy-"+domain+".gz");
  await Bun.write(file,Bun.gzipSync(Buffer.from(subset.join("\n"))));
  for(const [s,t] of await benchmark("test",base.homophones,file)){
    output.write(JSON.stringify({...extract(s,t),domain})+"\n");
  }
}
await output.end();
