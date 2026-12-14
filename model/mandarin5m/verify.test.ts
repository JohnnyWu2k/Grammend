import { expect, test } from "bun:test";
import { suggest } from "./suggest";
import { analyze } from "../../src/core/analyze";
import report from "./evaluation.json";
import audit from "./audit.json";

test("5M unique training rows and no evaluation group overlap",()=>{
  expect(audit.trainingRows).toBe(5_000_000);
  expect(audit.duplicates+audit.heldGroupOverlap).toBe(0);
});
test("held-out recovery improves without flagging more clean sentences per source",()=>{
  for(const source of Object.keys(report.test.baseline) as (keyof typeof report.test.baseline)[]){
    const before=report.test.baseline[source],after=report.test.combined[source];
    expect(after.hits).toBeGreaterThan(before.hits);
    expect(after.flags).toBeLessThanOrEqual(before.flags);
  }
});
test("the combined model requires review, respects protected spans and keeps clean examples",()=>{
  for(const [text,from,to] of [
    ["這份報告需要重心檢查。","心","新"],
    ["所有紀錄都畢須存放在圖書館內。","畢","必"],
    ["他很關心環境保戶的問題。","戶","護"]
  ] as const){
    const fixes=[...suggest(text)];
    expect(fixes).toHaveLength(1);
    expect(fixes[0]).toMatchObject({start:text.lastIndexOf(from),replacements:[to],reviewOnly:true});
    const pos=text.lastIndexOf(from);
    expect([...suggest(text.slice(0,pos)+to+text.slice(pos+1))]).toEqual([]);
    expect(analyze(text,{mode:"auto",spacing:false,homophoneModel:true},{homophones:suggest}).suggestions)
      .toMatchObject([{original:from,replacements:[to],reviewOnly:true}]);
    expect(analyze("`"+text+"`",{mode:"auto",spacing:false,homophoneModel:true},{homophones:suggest}).suggestions).toEqual([]);
  }
});
