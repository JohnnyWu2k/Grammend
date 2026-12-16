import { expect, test } from "bun:test";
import { analyze } from "../../src/core/analyze";
import { insertTranscript } from "../../src/ui/dictation";
import { candidateKey, candidateReading, EMPTY_PREFERENCES, exportChoices, history, rankCandidates, readSettings, validPair } from "../../src/ui/preferences";

test("keyboard keys and written Zhuyin share the same candidate preference", () => {
  for (const text of ["1l4fu04", "ㄅㄠˋ ㄑㄧㄢˋ", "ㄅㄠˋㄑㄧㄢˋ"]) {
    const suggestion = analyze(text, { mode: "zhuyin", spacing: false }).suggestions[0]!;
    expect(candidateReading(suggestion, "抱歉")).toBe("ㄅㄠˋ ㄑㄧㄢˋ");
  }
});

test("a saved candidate moves to the front only when present, without changing the default order", () => {
  const [suggestion] = analyze("ㄕˋ", { mode: "zhuyin", spacing: false }).suggestions;
  const replacements = suggestion!.replacements;
  const word = replacements[1]!;
  const reading = candidateReading(suggestion!, word)!;
  expect(reading).toBe("ㄕˋ");
  expect(rankCandidates(suggestion!, new Map([[reading + "~" + word, 1]])).replacements)
    .toEqual([word, replacements[0]!, ...replacements.slice(2)]);
  expect(rankCandidates(suggestion!, new Map([[reading + "~鰘", 1]]))).toBe(suggestion!);
  expect(rankCandidates(suggestion!, new Map()).replacements).toBe(replacements);
  expect(suggestion!.replacements[0]).not.toBe(word);
});

test("settings restore only supported values", () => {
  expect(readSettings({ mode: "mixed", spacing: "true", text: "draft" })).toEqual({});
  expect(readSettings({ mode: "zhuyin", spacing: false, text: "draft" }))
    .toEqual({ mode: "zhuyin", spacing: false });
});

test("candidate scores accept bounded alternatives without reverts, phrases or invented votes", () => {
  const s = analyze("hellp").suggestions[0]!;
  expect(candidateKey(s, "hello")).toBe("hellp~hello");
  expect(candidateKey(s, "missing")).toBeUndefined();
  expect(candidateKey({ ...s, category: "gemini" }, "hello")).toBeUndefined();
  expect(candidateKey({ ...s, replacements: ["hello"] }, "hello")).toBeUndefined();
  expect(candidateKey({ ...s, replacements: ["it's", "it’s"] }, "it's")).toBeUndefined();
  expect(candidateKey({ ...s, replacements: ["it's", "its"] }, "it's")).toBe("hellp~it's");
  expect(candidateKey({ ...s, original: "一", category: "chinese", replacements: ["衣", "醫"] }, "醫")).toBe("一~醫");
  for (const pair of ["a~a", "a~text here", "hello~a~b", "123~test", "=SUM(1)~x", "a".repeat(25) + "~bad"])
    expect(validPair(pair)).toBe(false);
  const ranked = rankCandidates(s, new Map([["hellp~hello", 3], ["hellp~help", 2]]));
  expect(ranked.replacements[0]).toBe("hello");
  expect(ranked.reviewOnly).toBe(true);
  expect(s.replacements[0]).toBe("help");
});

test("export counts a legacy reading once and keeps distinct choices separate", () => {
  const prefs = { ...EMPTY_PREFERENCES, candidates: new Map([["ㄕˋ","是"],["ㄅㄠˋ","報"]]),
    scores: new Map([["ㄕˋ~是", 3], ["ㄕˋ~試", 1], ["hellp~hello", 2]]) };
  expect(history(prefs)).toHaveLength(4);
  expect(exportChoices(prefs)).toBe("\uFEFFinput,choice,selections,legacy\r\nㄕˋ,是,3,true\r\nhellp,hello,2,false\r\nㄕˋ,試,1,false\r\nㄅㄠˋ,報,0,true\r\n");
});

test("dictation keeps punctuation, literal punctuation names and editor boundaries", () => {
  expect(insertTranscript("今天。", 2, "有逗號，還有句號").value).toBe("今天有逗號，還有句號。");
  expect(insertTranscript("Say now", 3, "comma, please!").value).toBe("Say comma, please! now");
  expect(insertTranscript("🙂Hi", 2, "Hi!").value).toBe("🙂Hi! Hi");
});
