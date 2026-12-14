// Publish first-party assets only. Never contact a model host from the editor.
import files from "../src/model-files.json";
import { mkdir, rename } from "node:fs/promises";

async function fetchWeight(url: string) {
  for (let attempt = 0; ; attempt++) {
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(240000) });
      if (!response.ok) throw Error("Model download failed with HTTP " + response.status);
      return new Uint8Array(await response.arrayBuffer());
    } catch (error) {
      if (attempt >= 2) throw error;
      await Bun.sleep(1000 * (attempt + 1));
    }
  }
}

await mkdir("public/ai", { recursive: true });
for (const [name, { source, size, sha }] of Object.entries(files)) {
  const dest = "public/ai/" + name;
  const valid = (data: Uint8Array) => data.length === size && Bun.CryptoHasher.hash("sha256", data, "hex") === sha;
  if ((await Bun.file(dest).exists()) && valid(await Bun.file(dest).bytes())) continue;
  const data = source.startsWith("https:") ? await fetchWeight(source) : await Bun.file(source).bytes();
  if (!valid(data)) throw Error("Unexpected model asset: " + name);
  await Bun.write(dest + ".tmp", data);
  await rename(dest + ".tmp", dest);
}
