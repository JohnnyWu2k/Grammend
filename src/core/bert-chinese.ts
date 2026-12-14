import { evidence } from "./bert-features";
import { bert } from "./bert";
import { readWikiModel, type WikiModel } from "./wiki-context";
import { readAsset } from "./model-store";
import { protectedRanges } from "./protected";
import ranker from "../../model/balanced/ranker.json";

async function loadTables() {
  const fresh = readWikiModel(await readAsset("context-5m.bin"));
  const talk = readWikiModel(await readAsset("spoken.bin"));
  const dict = new Map<string, number>();
  for (const line of new TextDecoder().decode(await readAsset("mcbopomofo.generated.txt")).split("\n")) {
    if (line.startsWith("#")) continue;
    const [, word, n] = line.split("|");
    if (word) dict.set(word, Math.log2(1 + Number(n)));
  }
  return { fresh, talk, dict };
}
let tables: ReturnType<typeof loadTables> | undefined;

// Feature order and float32 comparisons match model/balanced/rank.py.
export function rank(options: [string, ...number[]][], logits: number[]) {
  const original = options[0]!.slice(1) as number[];
  let best = -Infinity,
    choice = "";
  for (let j = 1; j < options.length; j++) {
    const [letter, ...x] = options[j]!;
    const rival = options.length === 2 ? -20 : Math.max(...logits.filter((_, k) => k > 0 && k !== j));
    const v = [
      logits[j]!,
      logits[0]!,
      logits[j]! - logits[0]!,
      logits[j]! - rival,
      Math.max(...logits) - logits[0]!,
      x[0]!,
      ...[1, 2, 3, 4, 6].map((k) => x[k]! - original[k]!),
      ...original.slice(1, 10),
      ...x.slice(1, 10),
      x[16]!,
      x[17]!,
    ].map(Math.fround);
    let score = ranker.bias;
    for (const tree of ranker.trees) {
      let node = tree[0]!;
      while (node.length > 1) node = tree[node[v[node[0]!]! <= node[1]! ? 2 : 3]!]!;
      score += node[0]!;
    }
    if (score > best) {
      best = score;
      choice = letter;
    }
  }
  return best >= ranker.threshold ? choice : undefined;
}

export async function balanced(text: string, base: WikiModel): Promise<WikiModel["suggest"]> {
  tables ??= loadTables().catch((error) => {
    tables = undefined;
    throw error;
  });
  const { fresh, talk, dict } = await tables;
  const protectedText = protectedRanges(text);
  const positions = evidence(text, base, fresh, talk, dict)
    .filter((p) => !protectedText.some((r) => p.i >= r.start && p.i < r.end))
    .slice(0, 3);
  const changes = new Map<number, string>();
  for (const { i, options } of positions) {
    const model = await bert("zh");
    const scores = await model.predict(text.slice(0, i), text.slice(i + 1));
    const peak = Math.max(...scores);
    const choice = rank(
      options,
      options.map(([c]) => (model.token(c) === 100 ? -18 : scores[model.token(c)]! - peak)),
    );
    if (choice) changes.set(i, choice);
  }
  return function* () {
    for (const [start, c] of changes)
      yield {
        start,
        end: start + 1,
        replacements: [c],
        category: "chinese",
        confidence: "medium",
        reviewOnly: true,
        message: "本機模型依同音與上下文建議用字，請確認原意。",
      };
  };
}
