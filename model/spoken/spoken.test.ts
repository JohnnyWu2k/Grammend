import {expect,test} from "bun:test";
import {analyze} from "../../src/core/analyze";
import {suggest} from "./suggest";
import corpus from "./corpus.json";
import report from "./results.json";

test("conversational suggestions require confirmation and respect protected spans",()=>{
  for(const [s,from,to] of [
    ["請問附進有什麼好吃的嗎？","進","近"],
    ["我們明天一啟去吃飯吧。","啟","起"],
    ["請問附近有地鐵戰嗎？","戰","站"]
  ] as const){
    const result=[...suggest(s)];
    expect(result).toHaveLength(1);
    expect(result[0]).toMatchObject({start:s.indexOf(from),replacements:[to],reviewOnly:true});
    expect([...suggest(s.replace(from,to))]).toEqual([]);
    expect(analyze(s,{mode:"auto",spacing:false,homophoneModel:true},{homophones:suggest}).suggestions)
      .toMatchObject([{original:from,replacements:[to],reviewOnly:true}]);
    expect(analyze("`"+s+"`",{mode:"auto",spacing:false,homophoneModel:true},{homophones:suggest}).suggestions).toEqual([]);
  }
});
test("both conversational domains gain recoveries without more extra suggestions on corrupted sentences",()=>{
  for(const name of ["tatoeba","crosswoz"]){
    const {before,after}=report.test.find(r=>r.name===name)!;
    expect(after.hits).toBeGreaterThan(before.hits);
    expect(after.extra).toBeLessThanOrEqual(before.extra);
  }
});
test("spoken frequency table contains complete sorted records",async()=>{
  const buf=await Bun.file(new URL("spoken.bin",import.meta.url)).arrayBuffer();
  const view=new DataView(buf);
  let offset=16+view.getUint32(4);
  for(const [index,width] of [[8,5],[12,7]] as const){
    let prev=-1;
    for(let n=view.getUint32(index);n>0;n--,offset+=width){
      const key=width===5?view.getUint32(offset):view.getUint16(offset)*2**32+view.getUint32(offset+2);
      if(key<=prev||view.getUint8(offset+width-1)<32)throw Error("Bad record");
      prev=key;
    }
  }
  expect(offset).toBe(buf.byteLength);
  expect(corpus.counts["train:crosswoz:usr"]+corpus.counts["train:crosswoz:sys"]).toBe(54203);
});
