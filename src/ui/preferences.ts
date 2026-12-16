import type { AnalysisOptions, Mode, Suggestion } from "../core/types";

export interface Preferences {
  settings: Partial<AnalysisOptions>;
  remember: boolean;
  scores: ReadonlyMap<string, number>;
  candidates: ReadonlyMap<string, string>;
}

export const EMPTY_PREFERENCES: Preferences = { settings: {}, remember: false, scores: new Map(), candidates: new Map() };
export const PREFERENCES_KEY = "grammend.preferences.v1";

export function isMode(value: unknown): value is Mode {
  return value === "auto" || value === "english" || value === "zhuyin";
}

export function readSettings(data: unknown): Partial<AnalysisOptions> {
  const settings: Partial<AnalysisOptions> = {};
  if (data && typeof data === "object") {
    if ("mode" in data && isMode(data.mode)) settings.mode = data.mode;
    if ("spacing" in data && typeof data.spacing === "boolean") settings.spacing = data.spacing;
  }
  return settings;
}

export function isCandidateReading(value: unknown): value is string {
  return typeof value === "string" && /^[ㄅ-ㄩ]{1,3}[ˊˇˋ˙]?( [ㄅ-ㄩ]{1,3}[ˊˇˋ˙]?){0,7}$/u.test(value);
}

export function isCandidateWord(value: unknown): value is string {
  return typeof value === "string" && /^\p{Script=Han}{1,8}$/u.test(value);
}

export function candidateReading(suggestion: Suggestion, word: string): string | undefined {
  const reading = suggestion.candidateReadings?.[word];
  if (isCandidateReading(reading) && isCandidateWord(word)) return reading;
}

// One short token or Zhuyin reading per side. Keep case, tones and
// genuine spelling differences. Never retain the draft or its context.
const normalize = (s: string) => s.normalize("NFC").replaceAll("’", "'");
const latin = /^(?=.{1,24}$)[A-Za-z]+(?:['-][A-Za-z]+)*$/;

export function validPair(key: string) {
  const [cue, word, ...rest] = key.split("~");
  if (!cue || !word || rest.length || cue === word || normalize(key) !== key) return false;
  return (isCandidateWord(word) && (isCandidateReading(cue) || isCandidateWord(cue)))
    || (latin.test(cue) && latin.test(word));
}

export function candidateKey(s: Suggestion, choice: string) {
  if (!["spelling", "grammar", "zhuyin", "chinese"].includes(s.category)
    || !s.replacements.includes(choice) || new Set(s.replacements.map(normalize)).size < 2) return;
  const cue = s.category === "zhuyin" ? candidateReading(s, choice) : s.original;
  if (!cue) return;
  const key = normalize(cue + "~" + choice);
  return validPair(key) ? key : undefined;
}

export function rankCandidates(s: Suggestion, scores: Preferences["scores"]): Suggestion {
  if (!scores.size || s.replacements.length < 2) return s;
  const ranked = s.replacements.map(word => ({ word, count: scores.get(candidateKey(s, word) ?? "") ?? 0 }));
  ranked.sort((a, b) => b.count - a.count);
  if (!ranked[0]?.count) return s;
  // A personal ranking never becomes a bulk correction.
  return { ...s, reviewOnly: true, replacements: ranked.map(row => row.word) };
}

export function history(value: Preferences) {
  const rows = new Map(value.scores);
  for (const [reading, word] of value.candidates) {
    const key = reading + "~" + word;
    // Older versions also saved batch edits. Display these without inventing votes.
    if (!rows.has(key)) rows.set(key, 0);
  }
  return [...rows].sort(([a, x], [b, y]) => y - x || a.localeCompare(b, "zh-TW"))
    .map(([key, count]) => {
      const [cue, word] = key.split("~") as [string, string];
      return { key, cue, word, count, legacy: value.candidates.get(cue) === word };
    });
}

export function exportChoices(value: Preferences) {
  const lines = history(value).map(({ cue, word, count, legacy }) =>
    [cue, word, count, legacy].join(","));
  return "\uFEFFinput,choice,selections,legacy\r\n" + lines.join("\r\n") + "\r\n";
}

export function readGuestPreferences(): Preferences {
  try {
    const data: { remember?: unknown; scores?: Record<string, unknown>; settings?: unknown; candidates?: Record<string, unknown> } =
      JSON.parse(localStorage.getItem(PREFERENCES_KEY) ?? "{}");
    const candidates = new Map<string, string>();
    for (const [reading, word] of Object.entries(data.candidates ?? {})) {
      if (isCandidateReading(reading) && isCandidateWord(word)) candidates.set(reading, word);
    }
    const scores = new Map<string, number>();
    for (const [key, count] of Object.entries(data.scores ?? {})) {
      if (validPair(key) && typeof count === "number" && Number.isSafeInteger(count) && count > 0)
        scores.set(key, count);
    }
    return { settings: readSettings(data.settings), candidates, remember: data.remember === true, scores };
  } catch {
    return EMPTY_PREFERENCES;
  }
}

export function storeGuestPreferences(preferences: Preferences): void {
  localStorage.setItem(PREFERENCES_KEY, JSON.stringify({
    remember: preferences.remember, scores: Object.fromEntries(preferences.scores),
    settings: preferences.settings, candidates: Object.fromEntries(preferences.candidates),
  }));
}
