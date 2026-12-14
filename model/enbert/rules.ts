// Existing rule and statistical suggestions, before BERT.
import { analyze } from "../../src/core/analyze";
import { readEnglishModel } from "../../src/core/english-context";
const english = readEnglishModel(await Bun.file("../../src/data/english-context.bin").arrayBuffer());
const texts: string[] = await Bun.stdin.json();
console.log(JSON.stringify(texts.map(text => analyze(text, {
  mode: "english", spacing: false, englishModel: true,
}, {english}).suggestions)));
