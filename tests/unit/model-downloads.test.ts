import { expect, spyOn, test } from "bun:test";
import { clean, download, inventory, packs } from "../../src/core/model-store";
import files from "../../src/model-files.json";
import { rerank, wordPieces } from "../../src/core/bert";
import type { Suggestion } from "../../src/core/types";

function cacheFixture() {
  const paths = new Set<string>();
  const responses = new Map<string, Response>();
  const path = (key: string | Request) =>
    typeof key === "string" ? key : key.url.slice("https://test.invalid".length);
  const store = {
    match: async (k: string) => paths.has(k) ? responses.get(k)?.clone() ?? new Response("installed") : undefined,
    keys: async () => Array.from(paths, (p) => new Request("https://test.invalid" + p)),
    delete: async (k: string | Request) => paths.delete(path(k)),
    put: async (k: string, value: Response) => {
      responses.set(k, value);
      paths.add(k);
    },
  } as unknown as Cache;
  return { store, paths };
}

test("Chinese and Zhuyin share weights until both are removed", async () => {
  const { store, paths } = cacheFixture();
  for (const m of ["zhuyin", "homophone", "english"] as const) {
    paths.add("/ai/installed/" + m);
    for (const a of packs[m]) paths.add("/ai/" + a + "?v=" + files[a].sha);
  }
  await clean(store, "zhuyin");
  expect((await inventory(store)).missing("zhuyin")).toEqual(["zhuyin-fourgrams.bin"]);
  await clean(store, "homophone");
  expect((await inventory(store)).ready).toEqual(["english"]);
  expect((await inventory(store)).missing("zhuyin")).toContain("zh.onnx");
  await clean(store, "english");
  expect(paths.size).toBe(0);
});

test("cancelled and corrupt downloads cannot mark a pack installed", async () => {
  const { store, paths } = cacheFixture();
  const controller = new AbortController();
  controller.abort();
  await expect(download(store, "english", controller.signal, () => {})).rejects.toThrow();
  const request = spyOn(globalThis, "fetch").mockResolvedValue(new Response("invalid"));
  try {
    await expect(download(store, "english", new AbortController().signal, () => {})).rejects.toThrow(
      "verification",
    );
    expect(paths.size).toBe(0);
  } finally {
    request.mockRestore();
  }
});

test("WordPiece uses longest tokens and one fallback per unknown word", () => {
  expect(
    wordPieces(
      "Playing ball!",
      new Map([
        ["play", 3],
        ["##ing", 4],
        ["!", 5],
      ]),
    ),
  ).toEqual([3, 4, 100, 5]);
});

test("context can reorder decoded choices and protect a likely English original", async () => {
  const model = {
    tokens: () => [],
    token: (s: string) => ["場", "廠", "open", "opened"].indexOf(s),
    predict: async () => new Float32Array([0, 5, 6, 2]),
  };
  const item: Suggestion = {
    id: "1",
    category: "zhuyin",
    start: 1,
    end: 2,
    original: "x",
    message: "",
    confidence: "medium",
    replacements: ["場", "廠"],
  };
  await rerank(item, "工x", model);
  expect(item.replacements).toEqual(["廠", "場"]);
  expect(item.reviewOnly).toBe(true);
  expect(
    await rerank(
      { ...item, category: "grammar", original: "open", replacements: ["opened"], start: 0, end: 4 },
      "open",
      model,
    ),
  ).toBe(false);
});

test("an update verifies the delta, keeps v1 usable after failure and commits the new version last", async () => {
  const { store, paths } = cacheFixture();
  const marker = "/ai/installed/english";
  const asset = "/ai/time.json?v=" + files["time.json"].sha;
  paths.add(marker);
  for (const a of packs.english) if (a !== "time.json") paths.add("/ai/" + a + "?v=" + files[a].sha);
  expect((await inventory(store)).updates).toEqual(["english"]);
  expect((await inventory(store)).ready).toEqual(["english"]);
  const old = new Set(paths);
  const signal = new AbortController().signal;
  const request = spyOn(globalThis, "fetch").mockResolvedValue(new Response("incomplete"));
  try {
    await expect(download(store, "english", signal, () => {})).rejects.toThrow("verification");
    await clean(store);
    expect(paths).toEqual(old);
    expect((await inventory(store)).ready).toEqual(["english"]);
    const head = await Bun.file(files["time.json"].source).bytes();
    request.mockResolvedValue(new Response(head));
    const progress: number[] = [];
    await download(store, "english", signal, n => progress.push(n));
    expect(progress.at(-1)).toBe(100);
    expect(progress.some(n => n > 0 && n < 100)).toBe(true);
    expect(request.mock.calls.map(args => args[0])).toEqual([asset, asset]);
    await clean(store);
    expect(paths).toEqual(new Set([...old, asset]));
    expect((await inventory(store)).updates).toEqual([]);
    await download(store, "english", signal, () => {});
    expect(request).toHaveBeenCalledTimes(2);
    await clean(store, "english");
    expect(paths.size).toBe(0);
  } finally {
    request.mockRestore();
  }
});

test("cleanup preserves other installed versions and never activates an uncommitted head", async () => {
  const { store, paths } = cacheFixture();
  const previous = "/ai/spoken.bin?v=previous";
  await store.put("/ai/installed/homophone", new Response(JSON.stringify([previous])));
  paths.add(previous);
  paths.add("/ai/installed/english");
  for (const a of packs.english) paths.add("/ai/" + a + "?v=" + files[a].sha);
  expect((await inventory(store)).updates).toContain("english");
  await clean(store);
  expect(paths.has(previous)).toBe(true);
  expect((await inventory(store)).missing("english")).toEqual(["time.json"]);
});
