import { expect, test } from "bun:test";
import { manualFeedback, geminiPreferences, makeCorrection, manualCorrection, withCorrectionMemory } from "../../src/core/correction-memory";

test("a manual replacement learns only the changed word and limited context", () => {
  const record = manualCorrection("Please use effect today.", "Please use affect today.");
  expect(record).toEqual({ before: "effect", after: "affect", left: "use ", right: " today", source: "manual" });
  expect(withCorrectionMemory("Please use effect today.", [], [record!])[0]).toMatchObject({
    original: "effect", replacements: ["affect"], confidence: "medium",
  });
  expect(withCorrectionMemory("Please use effect tomorrow.", [], [record!])).toEqual([]);
  expect(withCorrectionMemory("Please use effects today.", [], [record!])).toEqual([]);
  expect(manualCorrection("Please", "Please type today.")).toBeUndefined();
});

test("clear spelling drops context and the recorder skips protected text and long replacements", () => {
  expect(makeCorrection("type teh word", { start: 5, end: 8, original: "teh", replacement: "the" }, "rule", true))
    .toEqual({ before: "teh", after: "the", left: "", right: "", source: "rule" });
  expect(manualCorrection("please email foo@example.com", "please email bar@example.com")).toBeUndefined();
  expect(manualCorrection("請先看看", "word ".repeat(35))).toBeUndefined();
});

test("conflicting and reverted choices require review, including during Gemini review", () => {
  const text = "Please use effect today.";
  const record = manualCorrection(text, "Please use affect today.")!;
  const reverted = manualFeedback("Please use affect today.", text, [record])!;
  expect(reverted).toEqual({ ...record, left: "Please use ", source: "reverted" });
  const candidate = withCorrectionMemory(text, [], [record])[0]!;
  expect(withCorrectionMemory(text, [], [record, { ...record, after: "impact" }])[0]).toMatchObject({
    replacements: ["affect", "impact"], reviewOnly: true,
  });
  expect(withCorrectionMemory(text, [], [reverted, record])).toEqual([]);
  expect(withCorrectionMemory(text, [candidate], [reverted, record], false)[0]?.reviewOnly).toBe(true);
  expect(withCorrectionMemory(text, [], [record, reverted])[0]?.reviewOnly).toBe(true);
  expect(withCorrectionMemory(text, [], [record, record, reverted])[0]?.reviewOnly).toBeUndefined();
  expect(withCorrectionMemory('「' + text + '」', [], [record])[0]?.reviewOnly).toBe(true);
  expect(geminiPreferences(text, [reverted, record]).map(h => h.decision)).toEqual(["reverted"]);
  expect(geminiPreferences("A different draft.", [record])).toEqual([]);
});

test("unrelated drafts never become personal replacements, even with common punctuation", () => {
  expect(manualCorrection("Hello world", "My new draft")).toBeUndefined();
  expect(manualCorrection("Hello world.", "My new draft.")).toBeUndefined();
  expect(manualCorrection("舊的文章。", "新的草稿。")).toBeUndefined();
});

test("personal suggestions need two choices, stay manual in quotes and respect model review", () => {
  const text = "I use colour today.";
  const record = manualCorrection(text, "I use color today.")!;
  const first = withCorrectionMemory(text, [], [record])[0]!;
  expect(first.reviewOnly).toBe(true);
  expect(withCorrectionMemory(text, [], [record, record])[0]?.reviewOnly).toBeUndefined();
  expect(withCorrectionMemory("「" + text + "」", [], [record, record])[0]?.reviewOnly).toBe(true);
  expect(withCorrectionMemory(text, [{ ...first, category: "grammar" }], [record, record])[0]?.reviewOnly).toBe(true);
  expect(withCorrectionMemory(text, [], [{ ...record, source: "reverted" }, record, record])).toEqual([]);
});

test("repeated choices outrank a recent one-off suggestion, including for Gemini", () => {
  const text = "Please use effect today.";
  const record = manualCorrection(text, "Please use affect today.")!;
  const history = [{ ...record, after: "impact" }, record, record];
  expect(withCorrectionMemory(text, [], history)[0]).toMatchObject({
    replacements: ["affect", "impact"], reviewOnly: true,
  });
  expect(geminiPreferences(text, history).map(item => item.candidate)).toEqual(["affect", "impact"]);
  expect(geminiPreferences("We reuse effect today.", history)).toEqual([]);
  expect(geminiPreferences("Please use effect todays.", history)).toEqual([]);
});

test("ambiguous edits use wider context without crossing the saved fragment limit", () => {
  const original = "We use effect today only.";
  const prior = manualCorrection(original, "We use affect today only.")!;
  const alternate = manualCorrection(original, "We use impact today only.", [prior])!;
  expect(alternate).toMatchObject({ left: "We use ", right: " today only" });
  expect(withCorrectionMemory("They use effect today only.", [], [alternate])).toEqual([]);
  const chinese = manualCorrection("今天的會議記錄要在明天重新整理", "今天的會議記錄要再明天重新整理",
    [{ ...prior, before: "在" }])!;
  expect(chinese.left).toBe("今天的會議記錄要");
  expect(chinese.right).toBe("明天重新整理");
  const long = manualCorrection("Tomorrow please use effect today.", "Tomorrow please use impact today.", [prior])!;
  expect(long.left.length).toBeLessThanOrEqual(12);
});
