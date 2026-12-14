import { models, openStore, bytes, inventory, download, clean } from "../core/model-store";
import type { ModelName } from "../core/types";
import { onLocaleChange, t } from "./locale";

export function mountDownloads(changed: (m: ModelName, on: boolean) => void) {
  const panel = document.querySelector<HTMLElement>("#model-downloads")!;
  const names = { zhuyin: "注音轉換", homophone: "中文模型", english: "英文模型" };
  let state: Awaited<ReturnType<typeof inventory>> | undefined;
  let busy: ModelName | undefined,
    controller: AbortController | undefined,
    percent = 0;
  let error = "",
    unsupported = false;
  const rows = models.map((m) => {
    const row = document.createElement("div");
    row.className = "model-row";
    row.innerHTML =
      '<label class="settings-switch"><input type="checkbox" role="switch"><span></span></label><small></small><button type="button"></button><progress max="100"></progress>';
    panel.append(row);
    const input = row.querySelector("input")!,
      label = row.querySelector("span")!,
      detail = row.querySelector("small")!;
    const button = row.querySelector("button")!,
      bar = row.querySelector("progress")!;
    input.id = m + "-model";
    input.onchange = () => {
      try {
        localStorage.setItem("grammend.enabled." + m, String(input.checked));
      } catch {
        /* session only */
      }
      changed(m, input.checked);
    };
    button.onclick = async () => {
      if (busy) {
        controller?.abort();
        return;
      }
      const remove = state?.ready.includes(m);
      if (remove && !confirm(t("移除此模型？其他模型需要的共用檔案會保留。"))) return;
      error = "";
      busy = m;
      percent = 0;
      controller = remove ? undefined : new AbortController();
      render();
      try {
        const store = await openStore();
        const update = async () => {
          if (remove) return clean(store, m);
          try {
            await download(store, m, controller!.signal, (n) => {
              if (n !== percent) {
                percent = n;
                render();
              }
            });
          } finally {
            await clean(store);
          }
        };
        // Prevent a second tab from deleting shared files during installation.
        if (navigator.locks)
          await navigator.locks.request("grammend-models", { signal: controller?.signal }, update);
        else await update();
      } catch (e) {
        if (!controller?.signal.aborted)
          error =
            e instanceof DOMException && e.name === "QuotaExceededError"
              ? "儲存空間不足。"
              : "下載或驗證失敗，請重試。";
      } finally {
        busy = undefined;
        controller = undefined;
        await sync();
      }
    };
    return { m, input, label, detail, button, bar };
  });
  const message = document.createElement("p");
  message.setAttribute("role", "status");
  panel.append(message);
  function render() {
    for (const { m, input, label, detail, button, bar } of rows) {
      const ready = state?.ready.includes(m);
      const loading = busy === m && !!controller;
      input.disabled = !ready || !!busy;
      label.textContent = t(names[m]);
      button.disabled = !state || (!!busy && !loading);
      button.textContent = t(loading ? "取消" : ready ? "移除" : "下載");
      button.setAttribute("aria-label", button.textContent + " " + label.textContent);
      bar.setAttribute("aria-label", label.textContent);
      detail.textContent = loading
        ? percent + "%"
        : ready
          ? t("已下載")
          : state
            ? (bytes(state.missing(m)) / 1e6).toFixed(1) + " MB"
            : "";
      bar.hidden = !loading;
      bar.value = percent;
    }
    message.textContent = t(unsupported ? "這個瀏覽器無法儲存模型。" : error);
    message.hidden = !message.textContent;
  }
  async function sync() {
    if (busy) return;
    try {
      state = await inventory(await openStore());
      unsupported = false;
    } catch {
      state = undefined;
      unsupported = true;
    }
    for (const { m, input } of rows) {
      let enabled = input.checked;
      try {
        if (!state?.ready.includes(m)) localStorage.removeItem("grammend.enabled." + m);
        enabled = localStorage.getItem("grammend.enabled." + m) === "true";
      } catch {
        /* local storage may be blocked */
      }
      const checked = !!state?.ready.includes(m) && enabled;
      if (checked !== input.checked) {
        input.checked = checked;
        changed(m, checked);
      }
    }
    render();
  }
  onLocaleChange(render);
  window.addEventListener("focus", () => void sync());
  document.querySelector("#settings-toggle")!.addEventListener("click", () => void sync());
  render();
  void sync();
}
