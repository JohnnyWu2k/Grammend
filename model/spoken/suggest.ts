import {analyze} from "../../src/core/analyze";
import {choose,features} from "./features";
import {winner} from "./results.json";

export function* suggest(text:string){
  for(const c of choose(features(text),winner)){
    yield {start:c.start,end:c.start+1,replacements:[c.replacement],
      category:"chinese" as const,confidence:"medium" as const,reviewOnly:true,
      message:"口語模型依同音與上下文建議用字，請確認原意。"};
  }
}
if(import.meta.main){
  for(const text of process.argv.slice(2)){
    console.log(JSON.stringify(analyze(text,{mode:"auto",spacing:false,homophoneModel:true},{homophones:suggest}).suggestions));
  }
}
