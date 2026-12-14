import {protectedRanges} from "../../src/core/protected";
import {readWikiModel} from "../../src/core/wiki-context";
import {homophonePolicy} from "../../src/core/wiki-homophone-ranker";
import {benchmark} from "../wiki/benchmark";
import {features, choose, base} from "../spoken/features";
import {winner} from "../spoken/results.json";
import {best} from "../mandarin5m/evaluation.json";
import {pathToFileURL} from "node:url";
const cache=process.argv[2]!;
const fresh=readWikiModel(await Bun.file("../mandarin5m/context-5m.bin").arrayBuffer());
const talk=readWikiModel(await Bun.file("../spoken/spoken.bin").arrayBuffer());
const freq:Record<string,number>=homophonePolicy.frequencies;
const dict=new Map<string,number>();
for(const line of (await Bun.file("../../src/data/mcbopomofo.generated.txt").text()).split("\n")){
  if(line.startsWith("#"))continue;
  const [,word,n]=line.split("|");
  if(word)dict.set(word,Math.log2(1+Number(n)));
}
export function extract(text:string,target:string){
  const prior=features(text);
  const positions=[];
  for(let i=1;i<text.length-1;i++){
    const orig=text[i]!,group=base.homophones.get(orig);
    if(!group||!/[一-鿿]{3}/.test(text.slice(i-1,i+2)))continue;
    const a=text.charCodeAt(i-2)||0,b=text.charCodeAt(i-1),d=text.charCodeAt(i+1),e=text.charCodeAt(i+2)||0;
    const options: [string,...number[]][]=[];
    for(const letter of [orig,...group.replace(orig,"")]){
      const code=letter.charCodeAt(0);
      const row=prior.find(r=>r.start===i&&r.replacement===letter);
      const pairs=[base,fresh,talk].map(m=>[m.bigram(b,code),m.bigram(code,d)]);
      const l=Math.max(...pairs.map(p=>p[0]!)),r=Math.max(...pairs.map(p=>p[1]!));
      const tris=[base,fresh,talk].map(m=>Math.max(m.trigram(a,b,code),m.trigram(b,code,d),m.trigram(code,d,e)));
      const tri=Math.max(...tris);
      const support=Math.max(dict.get(text[i-1]+letter)??0,dict.get(letter+text[i+1])??0);
      const f=freq[letter]??0;
      const strength=(Math.max(l,r)+Math.min(l,r)*1.6+tri*2-.6*f)/64+support*.09;
      options.push([letter,Math.max(-6,row?.score??-6),strength,Math.min(l,r),Math.max(l,r),tri,f,support,...tris,...pairs.flat(),row?.positive??0,row?.negative??0]);
    }
    const suspicion=Math.max(...options.slice(1).map(o=>Math.max(Number(o[1]),Number(o[2])-Number(options[0]![2])-2.5)));
    if(suspicion>=-2.65)positions.push({i:Array.from(text.slice(0,i)).length,options,suspicion});
  }
  const compare=(policy:typeof winner)=>{
    const fixes=choose(prior,policy);
    return [Number(fixes.some(c=>text.slice(0,c.start)+c.replacement+text.slice(c.start+1)===target)),fixes.length];
  };
  return {text,target,positions:positions.sort((a,b)=>b.suspicion-a.suspicion).slice(0,3),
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
