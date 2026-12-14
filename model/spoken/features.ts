import {readWikiModel} from "../../src/core/wiki-context";
import {spokenFeatures} from "../../src/core/bert-features";
async function load(path:string) {
  return readWikiModel(await Bun.file(new URL(path,import.meta.url)).arrayBuffer());
}
export const base=await load("../../src/data/wiki-context.bin");
const fresh=await load("../mandarin5m/context-5m.bin");
const spoken=await load("spoken.bin");

export function features(text:string) {return spokenFeatures(text,base,fresh,spoken);}
export interface Policy {reward:number;penalty:number;threshold:number}
export function choose<T extends ReturnType<typeof features>[number]>(edits:T[],policy:Policy) {
  const score=(c:T)=>c.score+policy.reward*c.positive-policy.penalty*c.negative;
  return edits.filter(c=>score(c)>=policy.threshold)
    .sort((a,b)=>a.start-b.start||score(b)-score(a))
    .filter((c,i,all)=>i===0||all[i-1]!.start!==c.start);
}
