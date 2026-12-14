import { isProtected, overlaps, protectedRanges } from "./protected";
import { MAX_SUGGESTIONS, type Edit, type Suggestion } from "./types";

export interface Correction {
  before: string;
  after: string;
  left: string;
  right: string;
  source: "manual" | "rule" | "gemini" | "reverted";
}

export interface SavedCorrection extends Correction {
  id: string;
}

const maxFragment = 24;
const maxContext = 12;
const word = /[\p{L}\p{M}]/u;
const fragment = /^[\p{L}\p{M}\p{N}ˉˊˇˋ˙'’ ,.;/-]*$/u;

function isFragment(value: unknown, max: number): value is string {
  return typeof value === "string" && value.length <= max && fragment.test(value);
}

export function readCorrection(value: unknown): Correction | undefined {
  if (!value || typeof value !== "object") return;
  const { before, after, left, right, source } = value as Partial<Correction>;
  if (!isFragment(before, maxFragment) || !isFragment(after, maxFragment) || !before.trim()
    || !after.trim() || before === after || !isFragment(left, maxContext) || !isFragment(right, maxContext)
    || (source !== "manual" && source !== "rule" && source !== "gemini" && source !== "reverted")) return;
  return { before, after, left, right, source };
}

function context(text: string, start: number, end: number, protectedText: ReturnType<typeof protectedRanges>, extended = false): Pick<Correction, "left" | "right"> {
  // Widen only ambiguous choices. Never cross punctuation or a protected span.
  const leftPattern = extended ? /(?:(?<![a-z])(?:[a-z]{1,10} ){1,2}|\p{Script=Han}{1,8})$/iu
    : /(?:(?<![a-z])[a-z]{1,10} |\p{Script=Han}{1,4})$/iu;
  const rightPattern = extended ? /^(?:(?: [a-z]{1,10}){1,2}(?![a-z])|\p{Script=Han}{1,8})/iu
    : /^(?: [a-z]{1,10}(?![a-z])|\p{Script=Han}{1,4})/iu;
  const left = text.slice(Math.max(0, start - maxContext - 1), start).match(leftPattern)?.[0] ?? "";
  const right = text.slice(end, end + maxContext + 1).match(rightPattern)?.[0] ?? "";
  if (extended && (left.length > maxContext || right.length > maxContext
    || isProtected({ start: start - left.length, end: end + right.length }, protectedText))) {
    return context(text, start, end, protectedText, false);
  }
  return {
    left: isProtected({ start: start - left.length, end: start }, protectedText) ? "" : left,
    right: isProtected({ start: end, end: end + right.length }, protectedText) ? "" : right,
  };
}

export function makeCorrection(
  text: string, edit: Edit, source: Correction["source"], clearSpelling = false,
  protectedText = protectedRanges(text), records: readonly Correction[] = [],
): Correction | undefined {
  const { start, end, original, replacement } = edit;
  if (text.slice(start, end) !== original || isProtected(edit, protectedText)
    || protectedRanges(replacement).length || !word.test(original) || !word.test(replacement)) return;
  const ambiguous = records.some(r => r.before === original && (r.after !== replacement || r.source === "reverted"));
  const nearby = clearSpelling && !ambiguous ? { left: "", right: "" } : context(text, start, end, protectedText, ambiguous);
  return readCorrection({ before: original, after: replacement, ...nearby, source });
}

export function manualCorrection(before: string, after: string, records: readonly Correction[] = []): Correction | undefined {
  let start = 0;
  while (start < before.length && start < after.length && before[start] === after[start]) start++;
  let end = before.length;
  let newEnd = after.length;
  while (end > start && newEnd > start && before[end - 1] === after[newEnd - 1]) {
    end--;
    newEnd--;
  }
  // Pure insertions at the document boundaries are new writing.
  if (start === end && (start === 0 || start === before.length)) return;
  if (start === end && start === newEnd) return;
  // A midword edit should remember the word, not a single changed letter.
  while (start > 0 && /[A-Za-z]/.test(before[start - 1]!)) start--;
  while (end < before.length && newEnd < after.length && /[A-Za-z]/.test(before[end]!)) {
    end++;
    newEnd++;
  }
  // Replacing a whole draft without any unchanged context is not a word correction.
  if (!word.test(before.slice(0, start)) && !word.test(before.slice(end))) return;
  const edit = { start, end, original: before.slice(start, end), replacement: after.slice(start, newEnd) };
  return makeCorrection(before, edit, "manual", false, protectedRanges(before), records);
}

function matchesContext(record: Correction, nearby: { left: string; right: string }) {
  return record.left === nearby.left && record.right === nearby.right;
}

// Capture the original direction so a reversal is evidence against that change.
export function manualFeedback(before: string, after: string, records: readonly Correction[]) {
  const edit = manualCorrection(before, after, records);
  if (!edit) return;
  // A Chinese edit can share characters with its original and produce a narrower diff.
  for (const r of records) {
    if (r.source === "reverted" || before.length - after.length !== r.after.length - r.before.length) continue;
    const at = before.indexOf(r.left + r.after + r.right);
    if (at < 0) continue;
    const start = at + r.left.length;
    if (after === before.slice(0, start) + r.before + before.slice(start + r.after.length)) {
      const nearby = context(after, start, start + r.before.length, protectedRanges(after), true);
      return { before: r.before, after: r.after, ...nearby, source: "reverted" as const };
    }
  }
  const reverse = records.find(r => r.before === edit.after && r.after === edit.before
    && (matchesContext(r, edit) || (!r.left && !r.right)));
  return reverse && reverse.source !== "reverted"
    ? { ...edit, before: edit.after, after: edit.before, source: "reverted" as const } : edit;
}

// Firestore supplies newest entries first. A reversal discards older votes for
// that choice. Manual edits weigh more than accepting an offered alternative.
interface Choice {
  record: Correction;
  count: number;
  weight: number;
}

function matchingChoices(text: string, start: number, end: number, records: readonly Correction[],
  protectedText: ReturnType<typeof protectedRanges>): Choice[] {
  if (!records.length) return [];
  const nearby = context(text, start, end, protectedText);
  const wider = context(text, start, end, protectedText, true);
  const byWord = new Map<string, Choice>();
  const stopped = new Set<string>();
  for (const record of records) {
    const exact = matchesContext(record, wider);
    if (!exact && !matchesContext(record, nearby)) continue;
    const word = record.after;
    if (stopped.has(word)) continue;
    const choice = byWord.get(word) ?? { record, count: 0, weight: 0 };
    if (record.source === "reverted") {
      stopped.add(word);
    } else {
      choice.count++;
      choice.weight += (record.source === "manual" ? 2 : 1) * (exact ? 2 : 1);
    }
    byWord.set(word, choice);
  }
  return [...byWord.values()].sort((a, b) => b.weight - a.weight);
}

function groupCorrections(records: readonly Correction[]) {
  const groups = new Map<string, Correction[]>();
  for (const record of records) {
    const group = groups.get(record.before) ?? [];
    group.push(record);
    groups.set(record.before, group);
  }
  return groups;
}

function* occurrences(text: string, before: string, protectedText: ReturnType<typeof protectedRanges>) {
  for (let start = text.indexOf(before); start >= 0; start = text.indexOf(before, start + before.length)) {
    const end = start + before.length;
    if (/^[A-Za-z]/.test(before) && /[a-z]/i.test(text[start - 1] ?? "")) continue;
    if (/[A-Za-z]$/.test(before) && /[a-z]/i.test(text[end] ?? "")) continue;
    if (!isProtected({ start, end }, protectedText)) yield { start, end };
  }
}

export function withCorrectionMemory(
  text: string, rules: readonly Suggestion[], records: readonly Correction[], addPersonal = true,
): Suggestion[] {
  if (!records.length) return [...rules];
  const protectedText = protectedRanges(text);
  const quotations = Array.from(text.matchAll(/「[^」]*(?:」|$)|『[^』]*(?:』|$)|“[^”]*(?:”|$)|"[^"\n]*(?:"|$)/gm), m =>
    ({ start: m.index, end: m.index + m[0].length }));
  const personal: Suggestion[] = [];
  const groups = groupCorrections(records);
  if (addPersonal) {
    for (const [before, group] of groups) {
      if (personal.length >= MAX_SUGGESTIONS) break;
      if (!group.some(r => r.left || r.right)) continue;
      for (const range of occurrences(text, before, protectedText)) {
        if (personal.some(s => overlaps(s, range))) continue;
        const { start, end } = range;
        const choices = matchingChoices(text, start, end, group, protectedText);
        const candidates = choices.filter(c => c.count && (c.record.left || c.record.right));
        const first = candidates[0];
        if (!first) continue;
        const competing = rules.filter(rule => overlaps(rule, range));
        // A personal suggestion must never relax a model's individual review requirement.
        const reviewOnly = first.count < 2 || candidates.length > 1 || isProtected(range, quotations)
          || competing.some(rule => rule.reviewOnly || rule.start !== start || rule.end !== end
            || rule.replacements[0] !== first.record.after);
        personal.push({ start, end, id: `memory:${start}:${end}`, original: before,
          replacements: candidates.map(c => c.record.after), category: "memory", confidence: "medium",
          ...(reviewOnly ? { reviewOnly: true } : {}),
          message: reviewOnly ? "請個別確認這個用法。" : "依你的修正記錄建議，請確認用字。" });
        if (personal.length >= MAX_SUGGESTIONS) break;
      }
    }
  }
  const remaining = rules.filter(rule => !personal.some(item => overlaps(item, rule))).map(rule => {
    const group = groups.get(rule.original);
    if (!group) return rule;
    const history = matchingChoices(text, rule.start, rule.end, group, protectedText);
    const conflict = (history.length > 0 && isProtected(rule, quotations)) || history.some(({ record, count }) =>
      count === 0 ? rule.replacements.includes(record.after) : record.after !== rule.replacements[0]);
    return conflict ? { ...rule, reviewOnly: true, confidence: "medium" as const,
      message: "這個用法有不同選擇或曾被改回，請個別確認。" } : rule;
  });
  return [...personal, ...remaining].sort((a, b) => a.start - b.start || a.end - b.end);
}

export function geminiPreferences(text: string, records: readonly Correction[]) {
  const protectedText = protectedRanges(text);
  const hints = new Map<string, Choice>();
  for (const [before, group] of groupCorrections(records)) {
    if (!group.some(r => r.left || r.right)) continue;
    for (const { start, end } of occurrences(text, before, protectedText)) {
      for (const choice of matchingChoices(text, start, end, group, protectedText)) {
        const { left, right, after } = choice.record;
        if (!left && !right) continue;
        hints.set(JSON.stringify([left, before, right, after]), choice);
      }
    }
  }
  return [...hints.values()].sort((a, b) => Number(!b.count) - Number(!a.count) || b.weight - a.weight)
    .slice(0, 6).map(({ record, count }) => ({
      phrase: record.left + record.before + record.right, original: record.before, candidate: record.after,
      decision: count ? "accepted" : "reverted",
    }));
}
