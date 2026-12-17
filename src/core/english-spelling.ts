import inventory from "../data/english-confusions.json";
import weights from "../data/english-spelling.json";
import type { MaskedModel } from "./bert";
import { isProtected, overlaps, protectedRanges } from "./protected";
import { isKnownWord } from "./spelling";
import { MAX_SUGGESTIONS, type AnalysisResult } from "./types";

const pairs = new Map<string, string[]>();
for (const pair of inventory) {
  const a = pair[0]!, b = pair[1]!;
  pairs.set(a, [...(pairs.get(a) ?? []), b]);
  pairs.set(b, [...(pairs.get(b) ?? []), a]);
}

// Leave the base dictionary's short-word filter intact. Only the opt-in
// context pass may consider these alternatives, never a bulk correction.
function alternatives(word: string) {
  const listed = pairs.get(word);
  if (listed) return listed;
  if (word.length > 4 || isKnownWord(word)) return [];
  const pool = new Set<string>();
  function add(candidate: string) {
    if (candidate.length >= 3 && candidate !== word && isKnownWord(candidate)) pool.add(candidate);
  }
  for (let i = 0; i <= word.length; i++) {
    const left = word.slice(0, i), right = word.slice(i);
    add(left + right.slice(1));
    if (right.length > 1) add(left + right[1]! + right[0]! + right.slice(2));
    for (const letter of "abcdefghijklmnopqrstuvwxyz") {
      add(left + letter + right);
      add(left + letter + right.slice(1));
    }
  }
  return [...pool];
}

function score(features: number[]) {
  let total = weights.bias;
  for (const tree of weights.trees) {
    let node = tree[0]!;
    while (node.length === 4) {
      node = tree[features[node[0]!]! <= node[1]! ? node[2]! : node[3]!]!;
    }
    total += node[0]!;
  }
  return total;
}

const keyboard = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];
function rank(word: string, choices: string[], original: number, logits: Float32Array, model: MaskedModel) {
  let peak = -Infinity;
  for (const logit of logits) if (logit > peak) peak = logit;
  const scores = choices.map(choice => logits[model.token(choice)]!);
  const letters = [...word];
  const candidates = choices.map((choice, i) => {
    const value = scores[i]!;
    const margin = Math.min(16, value - Math.max(...scores.filter((_, j) => i !== j)));
    const gap = original === 100 ? 0 : value - logits[original]!;
    const diff = letters.filter((c, j) => c !== choice[j]).length;
    const swap = diff === 2 && [...word].sort().join("") === [...choice].sort().join("");
    const adjacent = diff === 1 && word.length === choice.length &&
      letters.some((c, j) => keyboard.some(row => row.includes(c + choice[j]!) || row.includes(choice[j]! + c)));
    // The trained tree splits expect this order and float32 rounding.
    const features = [
      value - peak, margin, gap, +(original === 100), word.length, choice.length - word.length,
      choices.length, +swap, +adjacent, +/(.)\1/.test(word), +/(.)\1/.test(choice), +pairs.has(word),
    ].map(Math.fround);
    return { choice, score: score(features), relative: features[0]!, margin: features[1]!, gap: features[2]! };
  });
  return candidates.sort((a, b) => b.score - a.score || b.relative - a.relative)[0]!;
}

export async function reviewSpelling(
  text: string, result: AnalysisResult, budget: number, load: () => Promise<MaskedModel>,
) {
  if (result.limited || budget <= 0 || text.length > 1024 || (text.match(/[a-z]+/gi) ?? []).length < 4) return;
  const protectedText = protectedRanges(text);
  let calls = Math.min(3, budget);
  for (const match of text.matchAll(/(?<![\p{L}\p{N}_'’-])[a-z]{3,12}(?![\p{L}\p{N}_'’-])/gu)) {
    if (calls <= 0 || result.suggestions.length >= MAX_SUGGESTIONS) break;
    const word = match[0], start = match.index, end = start + word.length;
    if (isProtected({ start, end }, protectedText)) continue;
    const item = result.suggestions.find(s => overlaps(s, { start, end }));
    if (item && (item.category !== "spelling" || item.confidence === "high" ||
      item.start !== start || item.end !== end || item.replacements.length < 2)) continue;
    const pool = item?.replacements ?? alternatives(word);
    if (!pool.length) continue;
    const model = await load();
    const original = model.token(word);
    const real = isKnownWord(word) || pool.some(choice => Math.abs(choice.length - word.length) > 1);
    if (real && original === 100) continue;
    const choices = pool.filter(choice => model.token(choice) !== 100);
    if (!choices.length) continue;
    calls--;
    const logits = await model.predict(text.slice(0, start), text.slice(end));
    const best = rank(word, choices, original, logits, model);
    if (item && best.choice === pool[0]) continue;
    const confusion = !item && (real || pairs.has(word));
    if (confusion && (original === 100 || best.gap < 5)) continue;
    if (best.score < (confusion ? 2 : 2.5) || best.margin < 0.5 ||
        (original !== 100 && best.gap < 3) || best.relative < -6) continue;
    if (item) {
      item.replacements = [best.choice, ...pool.filter(choice => choice !== best.choice)];
      item.reviewOnly = true;
    } else {
      result.suggestions.push({
        id: "spelling:" + start + ":" + end, start, end, original: word, replacements: [best.choice],
        category: "spelling", confidence: "medium", reviewOnly: true, message: "請依上下文確認拼字。",
      });
    }
  }
}
