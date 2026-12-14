import {protectedRanges} from "../../src/core/protected";
import {readWikiModel} from "../../src/core/wiki-context";
import {evidence} from "../../src/core/bert-features";
import {benchmark} from "../wiki/benchmark";
import {features, choose, base} from "../spoken/features";
import {winner} from "../spoken/results.json";
import {best} from "../mandarin5m/evaluation.json";
import {pathToFileURL} from "node:url";
const cache=process.argv[2]!;
const fresh=readWikiModel(await Bun.file("../mandarin5m/context-5m.bin").arrayBuffer());
const talk=readWikiModel(await Bun.file("../spoken/spoken.bin").arrayBuffer());
const dict=new Map<string,number>();
for(const line of (await Bun.file("../../src/data/mcbopomofo.generated.txt").text()).split("\n")){
  if(line.startsWith("#"))continue;
  const [,word,n]=line.split("|");
  if(word)dict.set(word,Math.log2(1+Number(n)));
}
export function extract(text:string,target:string){
  const prior=features(text);
  const positions=evidence(text,base,fresh,talk,dict).slice(0,3)
    .map(p=>({...p,i:Array.from(text.slice(0,p.i)).length}));
  const compare=(policy:typeof winner)=>{
    const fixes=choose(prior,policy);
    return [Number(fixes.some(c=>text.slice(0,c.start)+c.replacement+text.slice(c.start+1)===target)),fixes.length];
  };
  return {text,target,positions,
    general:compare({reward:0,penalty:0,threshold:best.threshold}),spoken:compare(winner)};
}
if(import.meta.main){
  if(process.argv[3]==="predict"){
    for(const text of [await Bun.stdin.text()]){
      const regions=protectedRanges(text);
      const row=extract(text,text);
      row.positions=row.positions.filter(p=>{
        const index=Array.from(text).slice(0,p.i).join("").length;
        return !regions.some(r=>r.start<=index&&index<r.end);
      });
      console.log(JSON.stringify(row));
    }
  }else{
    const lines=new TextDecoder().decode(Bun.gunzipSync(await Bun.file(cache+"/data.gz").bytes())).trim().split("\n");
    for(const part of process.argv.slice(3)){
      const output=Bun.file(cache+"/"+part+".jsonl").writer();
      for(const domain of ["daily","formal"]){
        const subset=lines.filter(s=>s.startsWith(part+"\t"+domain+":"));
        const file=pathToFileURL(cache+"/"+part+domain+".gz");
        await Bun.write(file,Bun.gzipSync(Buffer.from(subset.join("\n"))));
        const rows=await benchmark(part as "train"|"test"|"dev",base.homophones,file);
        let count=0,possible=0,corrupt=0;
        for(const [s,t] of rows){
          const data=extract(s,t);
          output.write(JSON.stringify({...data,domain})+"\n");
          count+=data.positions.length;
          if(s!==t){corrupt++;if(data.positions.some(p=>Array.from(s)[p.i]!==Array.from(t)[p.i]))possible++;}
        }
        console.log(part,domain,rows.length,count,possible,corrupt);
      }
      await output.end();
    }
  }

}
