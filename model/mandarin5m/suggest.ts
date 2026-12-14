// Run in this directory with bun suggest.ts '這份報告需要重心檢查。'
import {readWikiModel} from "../../src/core/wiki-context";
import {analyze} from "../../src/core/analyze";
import {candidates,combine} from "./combine";
import {best} from "./evaluation.json";

const base=readWikiModel(await Bun.file(new URL("../../src/data/wiki-context.bin",import.meta.url)).arrayBuffer());
const fresh=readWikiModel(await Bun.file(new URL("context-5m.bin",import.meta.url)).arrayBuffer());
export function* suggest(text:string) {
  const ranked=candidates(text,base,fresh)
    .map(c=>({...c,score:combine(c.scores,best.weight)}))
    .filter(c=>c.score>=best.threshold)
    .sort((a,b)=>a.start-b.start||b.score-a.score);
  for (const [i,c] of ranked.entries()) {
    if (ranked[i-1]?.start===c.start) continue;
    yield {start:c.start,end:c.start+1,replacements:[c.replacement],
      category:"chinese" as const,confidence:"medium" as const,reviewOnly:true,
      message:"本機模型依同音與上下文建議用字，請確認原意。"};
  }
}
if (import.meta.main) {
  for (const text of process.argv.slice(2)) {
    console.log(JSON.stringify(analyze(text,{mode:"auto",spacing:false,homophoneModel:true},{homophones:suggest}).suggestions));
  }
}
