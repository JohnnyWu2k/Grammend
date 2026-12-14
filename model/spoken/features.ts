import {readWikiModel} from "../../src/core/wiki-context";
import {candidates,combine} from "../mandarin5m/combine";
import {best} from "../mandarin5m/evaluation.json";

async function load(path:string) {
  return readWikiModel(await Bun.file(new URL(path,import.meta.url)).arrayBuffer());
}
export const base=await load("../../src/data/wiki-context.bin");
const fresh=await load("../mandarin5m/context-5m.bin");
const spoken=await load("spoken.bin");

export function features(text:string) {
  return candidates(text,base,fresh).map(c=>{
    const i=c.start;
    const a=text.charCodeAt(i-2)||0,b=text.charCodeAt(i-1);
    const d=text.charCodeAt(i+1),e=text.charCodeAt(i+2)||0;
    function evidence(x:number){
      const left=spoken.bigram(b,x),right=spoken.bigram(x,d);
      const tri=Math.max(spoken.trigram(a,b,x),spoken.trigram(b,x,d),spoken.trigram(x,d,e));
      return (tri+Math.min(left,right)+0.25*Math.max(left,right))/64;
    }
    return {start:i,replacement:c.replacement,score:combine(c.scores,best.weight),
      positive:evidence(c.replacement.charCodeAt(0)),negative:evidence(text.charCodeAt(i))};
  });
}
export interface Policy {reward:number;penalty:number;threshold:number}
export function choose<T extends ReturnType<typeof features>[number]>(edits:T[],policy:Policy) {
  const score=(c:T)=>c.score+policy.reward*c.positive-policy.penalty*c.negative;
  return edits.filter(c=>score(c)>=policy.threshold)
    .sort((a,b)=>a.start-b.start||score(b)-score(a))
    .filter((c,i,all)=>i===0||all[i-1]!.start!==c.start);
}
