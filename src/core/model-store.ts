import files from "../model-files.json";
import type { ModelName } from "./types";

export type Asset = keyof typeof files;
const wasm = "ort-wasm-simd-threaded.wasm";
const shared = [wasm, "zh.onnx", "zh.txt", "wiki-context.bin", "mcbopomofo.generated.txt"] as const;
export const packs: Record<ModelName, readonly Asset[]> = {
  zhuyin: [...shared, "zhuyin-fourgrams.bin"],
  homophone: [...shared, "context-5m.bin", "spoken.bin"],
  english: [wasm, "en.onnx", "en.txt", "english-context.bin", "time.json"],
};
export const models = Object.keys(packs) as ModelName[];
export const openStore = () => caches.open("grammend-models-v1");
const key = (a: Asset) => "/ai/" + a + "?v=" + files[a].sha;
const marker = (m: ModelName) => "/ai/installed/" + m;
export const bytes = (assets: readonly Asset[]) => assets.reduce((n, a) => n + files[a].size, 0);

export async function readAsset(a: Asset) {
  const response = await (await openStore()).match(key(a));
  if (!response) throw Error("Missing local model");
  const data = await response.arrayBuffer();
  if (data.byteLength !== files[a].size) throw Error("Incomplete local model");
  return data;
}

// The original release wrote just "installed". Its English pack lacked
// the temporal head. New markers commit the exact set of verified assets.
async function receipt(store: Cache, m: ModelName, paths: Set<string>) {
  const raw = await (await store.match(marker(m)))?.text();
  if (!raw) return [];
  if (raw === "installed") {
    return packs[m].filter(a => a !== "time.json").flatMap(a =>
      [...paths].filter(path => path.startsWith("/ai/" + a + "?v=")));
  }
  const keys: string[] = JSON.parse(raw);
  return keys;
}

export async function inventory(store: Cache) {
  const entries = await store.keys();
  const paths = new Set(entries.map((r) => new URL(r.url).pathname + new URL(r.url).search));
  const installed = models.filter(m => paths.has(marker(m)));
  const ready: ModelName[] = [];
  const updates: ModelName[] = [];
  const keep = new Set<string>();
  for (const m of installed) {
    const keys = await receipt(store, m, paths);
    keep.add(marker(m));
    keys.forEach(k => keep.add(k));
    const available = (a: Asset) => paths.has(key(a)) && keys.includes(key(a));
    if (!packs[m].every(available)) updates.push(m);
    // A missing optional head must never disable a working v1 English pack.
    if (packs[m].every(a => a === "time.json" || available(a))) ready.push(m);
  }
  const missing = (m: ModelName) => packs[m].filter((a) => !paths.has(key(a)));
  return { ready, installed, updates, missing, keep };
}

export async function clean(store: Cache, remove?: ModelName) {
  if (remove) await store.delete(marker(remove));
  const { keep } = await inventory(store);
  for (const r of await store.keys()) {
    const url = new URL(r.url);
    if (!keep.has(url.pathname + url.search)) await store.delete(r);
  }
}

export async function download(store: Cache, m: ModelName, signal: AbortSignal, progress: (n: number) => void) {
  const { missing } = await inventory(store);
  const assets = missing(m);
  const total = bytes(assets);
  const storage = await navigator.storage?.estimate?.();
  if (storage?.quota && storage.quota - (storage.usage ?? 0) < total)
    throw new DOMException("Storage", "QuotaExceededError");
  let done = 0;
  for (const a of assets) {
    signal.throwIfAborted();
    const response = await fetch(key(a), { signal, cache: "no-store", credentials: "omit", redirect: "error" });
    const reader = response.ok && response.body?.getReader();
    if (!reader) throw Error("No download stream");
    const data = new Uint8Array(files[a].size);
    let offset = 0;
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      data.set(chunk.value, offset);
      offset += chunk.value.length;
      progress(Math.min(99, Math.floor((100 * (done + offset)) / total)));
    }
    const digest = await crypto.subtle.digest("SHA-256", data);
    const sha = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
    if (offset !== data.length || sha !== files[a].sha) throw Error("Model verification failed");
    signal.throwIfAborted();
    await store.put(key(a), new Response(data));
    done += offset;
  }
  signal.throwIfAborted();
  // Replace the receipt last. Before this point the previous pack is live.
  await store.put(marker(m), new Response(JSON.stringify(packs[m].map(key))));
  progress(100);
}
