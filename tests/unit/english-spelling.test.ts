import { expect, test } from "bun:test";
import { prepareEnglishProjection, type MaskedModel } from "../../src/core/bert";
import { reviewSpelling } from "../../src/core/english-spelling";
import { type AnalysisResult } from "../../src/core/types";
import files from "../../src/model-files.json";
import patch from "../../src/data/english-projection.json";
import weights from "../../src/data/english-spelling.json";

function fixture(best: string, difference = 12) {
  const vocab = ["ship", "week", "weak", "tunnel", "tune", "tunes", "home"];
  const calls: string[] = [];
  const model: MaskedModel = {
    token(word) { return vocab.includes(word) ? vocab.indexOf(word) : 100; },
    tokens: () => [],
    async predict(left, right) {
      calls.push(left + "[MASK]" + right);
      const logits = new Float32Array(101);
      logits[vocab.indexOf(best)] = difference;
      return logits;
    },
  };
  return { calls, load: async () => model };
}

test("the English graph patch and spelling head match the reviewed assets", async () => {
  expect(patch.source).toBe(files["en.onnx"].sha);
  const head = Bun.file(new URL("../../src/data/english-spelling.json", import.meta.url));
  expect(Bun.CryptoHasher.hash("sha256", await head.bytes(), "hex")).toBe(
    "785ac58252e90994aec385b3393e7a5e117b0c647788614614c0d36846f47c2e",
  );
  expect(weights.trees.length).toBe(40);
  const buffer = new Uint8Array([1, 2, 3]);
  await expect(prepareEnglishProjection(buffer.buffer)).rejects.toThrow("Unrecognized English model");
  expect([...buffer]).toEqual([1, 2, 3]);
});

test("short unknowns and real words need evidence and must be reviewed", async () => {
  const result: AnalysisResult = { suggestions: [], limited: false };
  const ship = fixture("ship");
  await reviewSpelling("The hsip left the dock.", result, 8, ship.load);
  expect(ship.calls).toEqual(["The [MASK] left the dock."]);
  expect(result.suggestions[0]).toMatchObject({
    start: 4, end: 8, original: "hsip", replacements: ["ship"], reviewOnly: true,
  });
  const text = "He was too week to stand up.";
  result.suggestions = [];
  await reviewSpelling(text, result, 8, fixture("weak", 4).load);
  expect(result.suggestions).toHaveLength(0);
  await reviewSpelling(text, result, 8, fixture("weak").load);
  expect(result.suggestions[0]).toMatchObject({ original: "week", replacements: ["weak"], reviewOnly: true });
});

test("protected spans, names, grammar decisions and high confidence edits are preserved", async () => {
  const result: AnalysisResult = { suggestions: [], limited: false };
  const fail = async () => { throw Error("Should not request BERT"); };
  await reviewSpelling("I typed `hsip` into HSIP and Hsip.", result, 8, fail);
  await reviewSpelling("The hsip left the dock.", result, 0, fail);
  await reviewSpelling("The hsip left the dock.".repeat(60), result, 8, fail);
  for (const category of ["grammar", "spelling"] as const) {
    result.suggestions = [{
      id: "fixed", original: "hsip", start: 4, end: 8, replacements: ["ship", "hip"],
      category, confidence: category === "grammar" ? "medium" : "high", message: "",
    }];
    await reviewSpelling("The hsip left the dock.", result, 8, fail);
    expect(result.suggestions).toHaveLength(1);
  }
});

test("only existing choices may be reordered, and the extra mask pass is bounded", async () => {
  const result: AnalysisResult = {
    limited: false, suggestions: [{
      id: "spelling:4:9", start: 4, end: 9, original: "tunel", category: "spelling",
      replacements: ["tune", "tunnel", "tonel"], confidence: "medium", message: "",
    }],
  };
  await reviewSpelling("The tunel is long.", result, 8, fixture("tunnel").load);
  expect(result.suggestions[0]?.replacements).toEqual(["tunnel", "tune", "tonel"]);
  expect(result.suggestions[0]?.reviewOnly).toBe(true);
  const ship = fixture("ship");
  result.suggestions = [];
  await reviewSpelling("hsip hsip hsip hsip hsip", result, 8, ship.load);
  expect(ship.calls).toHaveLength(3);
});
