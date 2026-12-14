import { homophonePolicy } from "./wiki-homophone-ranker";
import type { WikiModel } from "./wiki-context";
import { candidates, combine } from "../../model/mandarin5m/combine";
import { best } from "../../model/mandarin5m/evaluation.json";

export function spokenFeatures(text: string, base: WikiModel, fresh: WikiModel, spoken: WikiModel) {
  return candidates(text, base, fresh).map((c) => {
    const i = c.start;
    const a = text.charCodeAt(i - 2) || 0,
      b = text.charCodeAt(i - 1);
    const d = text.charCodeAt(i + 1),
      e = text.charCodeAt(i + 2) || 0;
    function evidence(x: number) {
      const left = spoken.bigram(b, x),
        right = spoken.bigram(x, d);
      const tri = Math.max(spoken.trigram(a, b, x), spoken.trigram(b, x, d), spoken.trigram(x, d, e));
      return (tri + Math.min(left, right) + 0.25 * Math.max(left, right)) / 64;
    }
    return {
      start: i,
      replacement: c.replacement,
      score: combine(c.scores, best.weight),
      positive: evidence(c.replacement.charCodeAt(0)),
      negative: evidence(text.charCodeAt(i)),
    };
  });
}
const freq: Record<string, number> = homophonePolicy.frequencies;
export function evidence(
  text: string,
  base: WikiModel,
  fresh: WikiModel,
  talk: WikiModel,
  dict: Map<string, number>,
) {
  const prior = spokenFeatures(text, base, fresh, talk);
  const byPosition = new Map<number, Map<string, (typeof prior)[number]>>();
  for (const row of prior) {
    if (!byPosition.has(row.start)) byPosition.set(row.start, new Map());
    byPosition.get(row.start)!.set(row.replacement, row);
  }
  const positions = [];
  for (let i = 1; i < text.length - 1; i++) {
    const orig = text[i]!,
      group = base.homophones.get(orig);
    if (!group || !/[一-鿿]{3}/.test(text.slice(i - 1, i + 2))) continue;
    const a = text.charCodeAt(i - 2) || 0,
      b = text.charCodeAt(i - 1),
      d = text.charCodeAt(i + 1),
      e = text.charCodeAt(i + 2) || 0;
    const options: [string, ...number[]][] = [];
    for (const letter of [orig, ...group.replace(orig, "")]) {
      const code = letter.charCodeAt(0);
      const row = byPosition.get(i)?.get(letter);
      const pairs = [base, fresh, talk].map((m) => [m.bigram(b, code), m.bigram(code, d)]);
      const l = Math.max(...pairs.map((p) => p[0]!)),
        r = Math.max(...pairs.map((p) => p[1]!));
      const tris = [base, fresh, talk].map((m) =>
        Math.max(m.trigram(a, b, code), m.trigram(b, code, d), m.trigram(code, d, e)),
      );
      const tri = Math.max(...tris);
      const support = Math.max(dict.get(text[i - 1] + letter) ?? 0, dict.get(letter + text[i + 1]) ?? 0);
      const f = freq[letter] ?? 0;
      const strength = (Math.max(l, r) + Math.min(l, r) * 1.6 + tri * 2 - 0.6 * f) / 64 + support * 0.09;
      options.push([
        letter,
        Math.max(-6, row?.score ?? -6),
        strength,
        Math.min(l, r),
        Math.max(l, r),
        tri,
        f,
        support,
        ...tris,
        ...pairs.flat(),
        row?.positive ?? 0,
        row?.negative ?? 0,
      ]);
    }
    const suspicion = Math.max(
      ...options.slice(1).map((o) => Math.max(Number(o[1]), Number(o[2]) - Number(options[0]![2]) - 2.5)),
    );
    if (suspicion >= -2.65) positions.push({ i, options, suspicion });
  }
  return positions.sort((a, b) => b.suspicion - a.suspicion);
}
