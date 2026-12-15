import { ENGLISH_VERBS } from "../data/english-verbs";
import { bert } from "./bert";
import { inventory, openStore, readAsset } from "./model-store";
import { isProtected, overlaps, protectedRanges } from "./protected";
import { MAX_SUGGESTIONS, type AnalysisResult } from "./types";

interface Head {
  coef: number[];
  intercept: number;
  gate: { bias: number; trees: ([number] | [number, number, number, number])[][] };
  cutoff: number;
}

const alternatives = new Map<string, string[]>();
const past = new Set(["was", "were", "had"]);
const participles = new Set<string>();
for (const v of ENGLISH_VERBS) {
  past.add(v.past);
  participles.add(v.participle);
  if (["be", "have", "do", "read", "lie"].includes(v.base) || v.past === v.base) continue;
  alternatives.set(v.base, [v.past]);
  alternatives.set(v.third, [v.past]);
  alternatives.set(v.past, [v.base, v.third]);
}
for (const [verb, forms] of Object.entries({
  is: ["was"], am: ["was"], are: ["were"], were: ["are"], was: ["am", "is"],
  has: ["had"], have: ["had"], had: ["have", "has"],
})) alternatives.set(verb, forms);

const plural = new Set("we you they children people men women".split(" "));
const skip = new Set(
  "may might should shall could would can must will to did does do had have has been is are am was were the a an who that which".split(" "),
);
const adv = new Set("already just still never always often recently also probably really currently only".split(" "));
const anchors = [
  /\b(?:yesterday|ago|last (?:night|weekend|week|month|year|spring|summer|winter|autumn|fall|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b/,
  /\b(?:(?:in|of|by) (?:19|20)\d\d|back then|in those days|at that (?:time|moment)|the other day)\b/,
  /\b(?:before|when|until|by the time|by then|while|after)\b/,
  /\b(?:now|currently|nowadays|these days|at present|at the moment|as we speak)\b/,
  /\b(?:so far|to date|since|up to now|up to this point)\b/,
  /\b(?:tomorrow|next (?:week|year|month)|will|would|if|wish)\b/,
];

// Feature order, direction and float32 tree comparisons match faac54b's temporal reviewer.
export function contrast(left: string, word: string, right: string) {
  const forms = alternatives.get(word);
  if (!forms) return;
  const sides = [left.toLowerCase(), right.toLowerCase()];
  const flags = anchors.flatMap(pattern => sides.map(s => Number(pattern.test(s))));
  if (!flags.slice(0, 10).some(Boolean) || flags[10] || flags[11] ||
      sides.some(s => /\b(?:who|that|which|but|if|although|unless)\b/.test(s))) return;
  const words = sides.map(s => s.match(/[a-z]+/g) ?? []);
  const subject = words[0]!.reverse().find(w => !adv.has(w));
  if (!subject || skip.has(subject)) return;
  const next = words[1]!.find(w => !adv.has(w)) ?? "";
  if (["have", "has", "had"].includes(word) && !participles.has(next) && !/(ed|en)$/.test(next)) return;
  if (["was", "were", "is", "are", "am"].includes(word) && !next.endsWith("ing")) return;
  const bare = word === "was" ? subject === "i"
    : plural.has(subject) || subject === "i" || (subject.endsWith("s") && !["this", "news"].includes(subject));
  const other = forms[bare ? 0 : 1] ?? forms[0]!;
  flags.push(...words.map(list => Number(list.some(w => past.has(w) || w.endsWith("ed")))), 0, 0);
  return { other, flags };
}

function margin(head: Head, features: Float32Array) {
  let score = head.gate.bias;
  for (const tree of head.gate.trees) {
    let node = tree[0]!;
    while (node.length === 4) node = tree[features[node[0]]! <= node[1] ? node[2] : node[3]]!;
    score += node[0];
  }
  return score;
}

let loaded: Head | undefined;
async function load() {
  const state = await inventory(await openStore());
  if (!state.ready.includes("english") || state.updates.includes("english")) return;
  loaded ??= JSON.parse(new TextDecoder().decode(await readAsset("time.json")));
  return loaded;
}

export async function reviewTense(text: string, result: AnalysisResult, budget: number) {
  if (budget <= 0 || result.limited) return;
  const ranges = protectedRanges(text);
  let head: Head | undefined;
  for (const sentence of text.matchAll(/[^.!?。！？\n]+[.!?。！？]?/g)) {
    const s = sentence[0];
    if (s.length > 512 || !anchors.slice(0, 5).some(re => re.test(s.toLowerCase()))) continue;
    for (const match of s.matchAll(/(?<!['’-])\b[a-z]+\b(?!['’-])/g)) {
      const word = match[0];
      if (!alternatives.has(word)) continue;
      const start = sentence.index + match.index;
      const end = start + word.length;
      if (isProtected({ start, end }, ranges) ||
          result.suggestions.some(item => overlaps(item, { start, end }))) continue;
      const left = s.slice(0, match.index);
      const right = s.slice(match.index + word.length);
      const pair = contrast(left, word, right);
      if (!pair) continue;
      if (result.suggestions.length >= MAX_SUGGESTIONS || budget-- <= 0) return;
      head ??= await load();
      if (!head) return;
      const model = await bert("en");
      const { hidden, scores } = await model.infer(left, right);
      if (hidden?.length !== 768) throw Error("Missing decoder features");
      const direction = past.has(word) ? -1 : 1;
      const [p, q] = direction < 0 ? [word, pair.other] as const : [pair.other, word] as const;
      const a = model.token(p), b = model.token(q);
      const gap = a === 100 || b === 100 ? 0 : scores[a]! - scores[b]!;
      const projection = head.coef.reduce((sum, weight, i) => sum + weight * hidden[i]!, head.intercept);
      const features = new Float32Array([projection, gap, Number(p === "was" || p === "were"),
        Number(p === "had"), ...pair.flags]);
      if (direction * margin(head, features) >= head.cutoff) {
        result.suggestions.push({
          id: "grammar:" + start + ":" + end, start, end, original: word, replacements: [pair.other],
          confidence: "medium", category: "grammar", reviewOnly: true, message: "請依時間線索確認動詞時態。",
        });
      }
    }
  }
}
