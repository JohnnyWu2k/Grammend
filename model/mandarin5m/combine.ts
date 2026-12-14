import { reviewScore } from "../../src/core/review-confidence";
import type { WikiModel } from "../../src/core/wiki-context";

// Treat missing evidence as weak negative support, not an absolute veto.
export function candidates(text: string, base: WikiModel, fresh: WikiModel) {
  const result = new Map<string, {start: number; replacement: string; scores: number[]}>();
  for (const [index, model] of [base, fresh].entries()) {
    for (const c of model.rankHomophones(text)) {
      const score = reviewScore(text, c, model);
      if (!Number.isFinite(score)) continue;
      const key = c.start + ":" + c.replacement;
      const item = result.get(key) ?? {start:c.start, replacement:c.replacement, scores:[-Infinity,-Infinity]};
      item.scores[index] = score;
      result.set(key, item);
    }
  }
  return [...result.values()];
}

export function combine(scores: number[], weight: number) {
  if (weight === 0 || weight === 1) return scores[weight]!;
  return (1-weight)*Math.max(-3,scores[0]!) + weight*Math.max(-3,scores[1]!);
}
