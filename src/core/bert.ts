import loader from "../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url";
import * as ort from "onnxruntime-web/wasm";
import projection from "../data/english-projection.json";
import mapping from "../data/bert-t2s.json";
import { readAsset } from "./model-store";
import type { Suggestion } from "./types";

type Language = "zh" | "en";
const simplified: Record<string, string> = mapping;
const sessions = new Map<Language, Promise<Session>>();
let initialized: Promise<void> | undefined;
interface Prediction {
  scores: Float32Array;
  hidden?: Float32Array;
}
export interface MaskedModel {
  tokens(text: string): number[];
  token(word: string): number;
  predict(before: string, after: string): Promise<Float32Array>;
}

interface Session extends MaskedModel {
  infer(before: string, after: string): Promise<Prediction>;
}

export function bert(lang: Language): Promise<Session> {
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

// The pinned en.onnx already describes the decoder input as a GraphProto
// value_info (field 13). Promote it to an output (12) in the private buffer,
// never in Cache Storage. No second model, protobuf reserialization or copy.
const decoderInput = "/cls/predictions/transform/LayerNorm/Add_1_output_0";
export function exposeDecoder(data: ArrayBuffer) {
  const tail = new Uint8Array(data, Math.max(0, data.byteLength - 512));
  const tag = "\x6a\x3b\x0a\x33" + decoderInput + "\x12\x04\x0a\x02\x08\x01";
  const pos = String.fromCharCode(...tail).indexOf(tag);
  if (pos < 0) return false;
  tail[pos] = 0x62;
  return true;
}

// Only mutate the private response buffer. The byte offsets belong to one exact
// graph, so even a same-size model update must be revalidated before patching.
export async function prepareEnglishProjection(data: ArrayBuffer) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  const sha = Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("");
  if (sha !== projection.source) throw Error("Unrecognized English model");
  const bytes = new Uint8Array(data);
  const { to, start, end } = projection.move;
  bytes.copyWithin(to, start, end);
  for (const write of projection.writes) {
    bytes.set(Uint8Array.from(atob(write.bytes), c => c.charCodeAt(0)), write.at);
  }
  if (!exposeDecoder(data)) throw Error("Missing decoder output");
}

async function create(lang: Language): Promise<Session> {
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
  const data = await readAsset(lang === "zh" ? "zh.onnx" : "en.onnx");
  if (lang === "en") await prepareEnglishProjection(data);
  const session = await ort.InferenceSession.create(data, {
    executionProviders: ["wasm"],
  });
  const memo = new Map<string, Prediction>();
  async function infer(before: string, after: string) {
    const limit = lang === "zh" ? 8 : 12;
    const left = tokens(before.slice(lang === "zh" ? -8 : -96)).slice(-limit);
    const right = tokens(after.slice(0, lang === "zh" ? 8 : 96)).slice(0, limit);
    const ids = [101, ...left, 103, ...right, 102];
    const key = ids.join(",");
    const cached = memo.get(key);
    if (cached) return cached;
    const mask = left.length + 1;
    const feeds: Record<string, ort.Tensor> = {};
    for (const name of session.inputNames) {
      if (lang === "en" && name === "mask_index") {
        feeds[name] = new ort.Tensor("int64", BigInt64Array.of(BigInt(mask)), [1]);
        continue;
      }
      const input = name === "input_ids" ? ids : ids.map(() => (name === "attention_mask" ? 1 : 0));
      feeds[name] = new ort.Tensor("int64", BigInt64Array.from(input, BigInt), [1, ids.length]);
    }
    const output = await session.run(feeds);
    try {
      const logits = output[session.outputNames[0]!]!;
      // English Gather projects just the requested row. Chinese still returns the sequence.
      const offset = lang === "en" ? 0 : mask * words.length;
      const scores = (logits.data as Float32Array).slice(offset, offset + words.length);
      const hidden = lang === "en"
        ? (output[decoderInput]!.data as Float32Array).slice(mask * 768, (mask + 1) * 768)
        : undefined;
      if (memo.size >= 24) memo.delete(memo.keys().next().value!);
      const result = { scores, hidden };
      memo.set(key, result);
      return result;
    } finally {
      for (const tensor of Object.values(output)) tensor.dispose();
    }
  }
  return {
    tokens, token, infer,
    async predict(before, after) {
      return (await infer(before, after)).scores;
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
