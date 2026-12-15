import { expect, test } from "bun:test";
import { contrast, reviewTense } from "../../src/core/english-tense";
import { exposeDecoder } from "../../src/core/bert";

test("tense proposals keep aspect and require time cues", () => {
  expect(contrast("Earlier last year they ", "choose", " an office.")?.other).toBe("chose");
  expect(contrast("To date he ", "had", " visited twice.")?.other).toBe("has");
  expect(contrast("While I ", "am", " eating, the phone rang.")?.other).toBe("was");
  expect(contrast("Today she ", "is", " at school.")).toBeUndefined();
  expect(contrast("Yesterday they ", "have", " an appointment.")).toBeUndefined();
  expect(contrast("If we ", "went", " now, we could make it.")).toBeUndefined();
  expect(contrast("He ", "chose", " a book.")).toBeUndefined();
});

test("protected text and exhausted budgets do not attempt a model load", async () => {
  const result = { suggestions: [], limited: false };
  await reviewTense("`Yesterday I am packing.` I am packing.", result, 8);
  await reviewTense("Yesterday I am packing.", result, 0);
  expect(result.suggestions).toEqual([]);
});

test("only a recognized ONNX value_info tag can become a graph output", () => {
  const data = new TextEncoder().encode("\x6a\x3b\x0a\x33/cls/predictions/transform/LayerNorm/Add_1_output_0\x12\x04\x0a\x02\x08\x01");
  const expected = data.slice();
  expected[0] = 0x62;
  expect(exposeDecoder(data.buffer)).toBe(true);
  expect(data).toEqual(expected);
  expect(exposeDecoder(data.buffer)).toBe(false);
});
