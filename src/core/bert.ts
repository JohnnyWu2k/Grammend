import loader from "../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url";
import * as ort from "onnxruntime-web/wasm";
import mapping from "../data/bert-t2s.json";
import { readAsset } from "./model-store";
import type { Suggestion } from "./types";

type Language = "zh" | "en";
const simplified: Record<string, string> = mapping;
const sessions = new Map<Language, Promise<MaskedModel>>();
let initialized: Promise<void> | undefined;
export interface MaskedModel {
  tokens(text: string): number[];
  token(word: string): number;
  predict(before: string, after: string): Promise<Float32Array>;
}

export function bert(lang: Language): Promise<MaskedModel> {
  const existing = sessions.get(lang);
  if (existing) return existing;
  const session = create(lang).catch((error) => {
    sessions.delete(lang);
    throw error;
  });
  sessions.set(lang, session);
  return session;
}

// Greedy WordPiece for English words and punctuation. Never send text to a tokenizer service.
export function wordPieces(text: string, vocab: Map<string, number>): number[] {
  return (text.toLowerCase().match(/[a-z0-9]+|[^\s]/gu) ?? []).flatMap((word) => {
    const result: number[] = [];
    for (let start = 0; start < word.length; ) {
      let end = word.length;
      for (; end > start; end--) {
        const id = vocab.get((start ? "##" : "") + word.slice(start, end));
        if (id !== undefined) {
          result.push(id);
          break;
        }
      }
      if (start === end) return [100];
      start = end;
    }
    return result;
  });
}

async function create(lang: Language): Promise<MaskedModel> {
  initialized ??= readAsset("ort-wasm-simd-threaded.wasm")
    .then((data) => {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = { mjs: new URL(loader, location.href).href };
      ort.env.wasm.wasmBinary = data;
    })
    .catch((error) => {
      initialized = undefined;
      throw error;
    });
  await initialized;
  const words = new TextDecoder()
    .decode(await readAsset(lang === "zh" ? "zh.txt" : "en.txt"))
    .trimEnd()
    .split("\n");
  const vocab = new Map(words.map((v, i) => [v, i]));
  if (vocab.get("[MASK]") !== 103) throw Error("Wrong tokenizer");
  const token = (s: string) =>
    vocab.get(lang === "zh" ? (simplified[s] ?? s) : s.toLowerCase()) ?? vocab.get(s) ?? 100;
  const tokens = (s: string) => (lang === "zh" ? Array.from(s.replace(/\s/g, ""), token) : wordPieces(s, vocab));
  const session = await ort.InferenceSession.create(await readAsset(lang === "zh" ? "zh.onnx" : "en.onnx"), {
    executionProviders: ["wasm"],
  });
  const memo = new Map<string, Float32Array>();
  return {
    tokens,
    token,
    async predict(before, after) {
      const limit = lang === "zh" ? 8 : 12;
      const left = tokens(before.slice(lang === "zh" ? -8 : -96)).slice(-limit);
      const right = tokens(after.slice(0, lang === "zh" ? 8 : 96)).slice(0, limit);
      const ids = [101, ...left, 103, ...right, 102];
      const key = ids.join(",");
      const cached = memo.get(key);
      if (cached) return cached;
      const feeds: Record<string, ort.Tensor> = {};
      for (const name of session.inputNames) {
        const input = name === "input_ids" ? ids : ids.map(() => (name === "attention_mask" ? 1 : 0));
        feeds[name] = new ort.Tensor("int64", BigInt64Array.from(input, BigInt), [1, ids.length]);
      }
      const output = await session.run(feeds);
      const logits = output[session.outputNames[0]!]!;
      const offset = (left.length + 1) * words.length;
      const scores = (logits.data as Float32Array).slice(offset, offset + words.length);
      logits.dispose();
      if (memo.size >= 24) memo.delete(memo.keys().next().value!);
      memo.set(key, scores);
      return scores;
    },
  };
}

// Rerank decoded strings only at their differing characters. Keep the decoder's
// segmentation when lengths differ, and never add arbitrary vocabulary words.
export async function rerank(item: Suggestion, text: string, model: MaskedModel): Promise<boolean> {
  const before = text.slice(0, item.start),
    after = text.slice(item.end);
  const choices = item.replacements;
  const zh = item.category === "zhuyin";
  if (!choices.length || item.confidence === "high") return true;
  if (!zh) {
    if (
      !/^[A-Za-z]+$/.test(item.original) ||
      !choices.every((c) => /^[A-Za-z]+$/.test(c) && model.token(c) !== 100)
    )
      return true;
    const logits = await model.predict(before, after);
    const score = (w: string) => logits[model.token(w)]!;
    const sorted = [...choices].sort((a, b) => score(b) - score(a));
    if (model.token(item.original) !== 100 && score(item.original) > score(sorted[0]!) + 2) return false;
    if (score(sorted[0]!) > score(choices[0]!) + 1) {
      item.replacements = sorted;
      item.reviewOnly = true;
    }
    return true;
  }
  const first = choices[0]!;
  const same = choices.filter((c) => c.length === first.length && /^[一-鿿]+$/.test(c));
  if (same.length < 2 || same[0] !== first) return true;
  const scores = same.map(() => 0);
  let masks = 0;
  for (let i = 0; i < first.length && masks < 3; i++) {
    if (same.every((c) => c[i] === first[i]) || same.some((c) => model.token(c[i]!) === 100)) continue;
    const left = before + first.slice(0, i),
      right = first.slice(i + 1) + after;
    if (!/[一-鿿]/.test(left.slice(-8) + right.slice(0, 8))) continue;
    const logits = await model.predict(left, right);
    same.forEach((c, j) => {
      scores[j] = scores[j]! + logits[model.token(c[i]!)]!;
    });
    masks++;
  }
  const best = Math.max(...scores);
  if (best > scores[0]! + 2) {
    const choice = same[scores.indexOf(best)]!;
    item.replacements = [choice, ...choices.filter((c) => c !== choice)];
    item.reviewOnly = true;
  }
  return true;
}
