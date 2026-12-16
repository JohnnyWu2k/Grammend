import { expect, test } from "bun:test";
import { dictationLanguage } from "../../src/ui/dictation";

test("explicit dictation languages take precedence over draft and UI", () => {
  expect(dictationLanguage("en-US", "你好", "zh-Hant")).toBe("en-US");
  expect(dictationLanguage("zh-TW", "Hello there!", "en")).toBe("zh-TW");
});

test("auto chooses one language from the draft and breaks ties with the UI", () => {
  expect(dictationLanguage("auto", "我在用 Grammend。", "en")).toBe("zh-TW");
  expect(dictationLanguage("auto", "ㄋㄧˇ ㄏㄠˇ", "en")).toBe("zh-TW");
  expect(dictationLanguage("auto", "I’m writing in English.", "zh-Hant")).toBe("en-US");
  expect(dictationLanguage("auto", "Hi 你", "zh-Hant")).toBe("zh-TW");
  expect(dictationLanguage("auto", "123…", "en-US")).toBe("en-US");
  expect(dictationLanguage("auto", "", "zh-Hant")).toBe("zh-TW");
});
