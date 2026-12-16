import { MAX_TEXT_LENGTH, type TextRange } from "../core/types";
import type { RichEditor } from "./rich-editor";
import { onLocaleChange, t } from "./locale";

interface Recognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  processLocally?: boolean;
  start(): void;
  stop(): void;
  abort(): void;
  onresult: (event: { results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void;
  onerror: (event: { error: string }) => void;
  onend: () => void;
}

interface Engine {
  new(): Recognition;
  available?(options: { langs: string[]; processLocally: true }): Promise<string>;
}

function join(left: string, right: string) {
  const space = /[A-Za-z0-9.!?,]$/.test(left) && /^[A-Za-z0-9]/.test(right);
  return left + (space ? " " : "") + right;
}

export function insertTranscript(text: string, position: number, transcript: string) {
  const left = join(text.slice(0, position), transcript.trim());
  return { value: join(left, text.slice(position)), end: left.length };
}

const errors: Record<string, string> = {
  "not-allowed": "未取得麥克風權限，請檢查網站權限。",
  "service-not-allowed": "瀏覽器不允許使用語音服務。",
  "audio-capture": "無法使用麥克風，請檢查裝置。",
  "no-speech": "沒有聽到語音，請再試一次。",
  "language-not-supported": "目前的辨識方式不支援此語言。",
  network: "無法連上語音服務。",
};

export function mountDictation(
  editor: RichEditor, version: () => number | undefined,
  commit: (value: string, range: TextRange, version: number) => boolean,
) {
  const api = window as Window & { SpeechRecognition?: Engine; webkitSpeechRecognition?: Engine };
  const Engine = api.SpeechRecognition ?? api.webkitSpeechRecognition;
  const mic = document.querySelector<HTMLButtonElement>("#mic")!;
  const panel = document.querySelector<HTMLElement>("#speech-panel")!;
  const language = document.querySelector<HTMLSelectElement>("#speech-language")!;
  const start = document.querySelector<HTMLButtonElement>("#speech-start")!;
  const cancel = document.querySelector<HTMLButtonElement>("#speech-cancel")!;
  const status = document.querySelector<HTMLElement>("#speech-status")!;
  let active: Recognition | undefined;
  let local = false;
  let pending = false;
  let finishing = false;
  let message = "";
  let probe = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let caret: { version: number; range: TextRange } | undefined;

  // Setting a DOM selection inside a contenteditable can summon a phone keyboard.
  // Keep offsets separately and restore them only through ordinary editor undo.
  function remember() {
    const v = version();
    const selection = getSelection();
    if (v !== undefined && document.activeElement === editor && selection?.rangeCount &&
        editor.contains(selection.anchorNode) && editor.contains(selection.focusNode)) {
      caret = { version: v, range: { start: editor.selectionStart, end: editor.selectionEnd } };
    }
  }
  document.addEventListener("selectionchange", remember);
  mic.addEventListener("pointerdown", remember);
  editor.addEventListener("input", () => { caret = undefined; });

  function render() {
    status.textContent = t(message);
    mic.setAttribute("aria-expanded", String(!panel.hidden));
    mic.classList.toggle("listening", !!active);
    mic.querySelector("span")!.textContent = t(active ? "停止輸入" : "語音輸入");
    mic.disabled = finishing;
    language.disabled = !!active;
    start.hidden = !!active;
    start.disabled = pending || !Engine || !!active;
    start.textContent = t(pending ? "檢查中…" : local ? "在裝置上開始" : "使用瀏覽器辨識");
  }

  function finish(note: string) {
    const current = active;
    active = undefined;
    probe++;
    clearTimeout(timer);
    finishing = pending = false;
    panel.hidden = true;
    message = note;
    render();
    try { current?.abort(); } catch { /* already stopped */ }
  }

  async function checkLanguage() {
    const attempt = ++probe;
    pending = true;
    message = "";
    render();
    let supported = false;
    try {
      if (Engine?.available && "processLocally" in Engine.prototype) {
        const availability = await Promise.race([
          Engine.available({ langs: [language.value], processLocally: true }),
          new Promise(resolve => setTimeout(resolve, 4000)),
        ]);
        supported = availability === "available";
      }
    } catch { /* Only offer the clearly labelled browser mode. */ }
    if (attempt !== probe) return;
    local = supported;
    pending = false;
    message = local ? "可在裝置上辨識。" : "無法確認本機辨識，使用瀏覽器可能需要網路。";
    render();
  }

  language.onchange = checkLanguage;
  cancel.onclick = () => finish("已取消語音輸入。");
  mic.onclick = () => {
    if (active) {
      finishing = true;
      message = "正在完成辨識…";
      render();
      timer = setTimeout(() => finish("語音辨識逾時，請重試。"), 10000);
      try { active.stop(); } catch { finish("無法停止辨識，請重試。"); }
      return;
    }
    if (!panel.hidden) return finish("");
    editor.blur();
    if (!Engine || !window.isSecureContext) return finish("此瀏覽器或連線不支援語音輸入。");
    panel.hidden = false;
    language.value = document.documentElement.lang === "en" ? "en-US" : "zh-TW";
    void checkLanguage();
  };
  start.onclick = () => {
    if (pending || active || !Engine || panel.hidden) return;
    const v = version();
    if (v === undefined) return finish("請先完成目前的輸入。");
    const text = editor.value;
    const range = caret?.version === v ? caret.range : { start: text.length, end: text.length };
    let transcript = "";
    try {
      const recognition = new Engine();
      recognition.lang = language.value;
      recognition.continuous = false;
      recognition.interimResults = false;
      if (local) {
        recognition.processLocally = true;
        if (!recognition.processLocally) return finish("目前的辨識方式不支援此語言。");
      }
      active = recognition;
      recognition.onresult = event => {
        if (recognition !== active) return;
        transcript = Array.from(event.results).filter(r => r.isFinal)
          .reduce((value, r) => join(value, r[0].transcript), "").trim();
      };
      recognition.onerror = event => {
        if (recognition === active) finish(errors[event.error] ?? "無法辨識語音，請重試。");
      };
      recognition.onend = () => {
        if (recognition !== active) return;
        active = undefined;
        if (!transcript) return finish(errors["no-speech"]!);
        // Append after selected text, never overwrite an existing selection.
        const { value, end } = insertTranscript(text, range.end, transcript);
        if (value.length > MAX_TEXT_LENGTH) return finish("超過字元上限，未加入語音文字。");
        if (!commit(value, range, v)) return finish("草稿已變更，未加入語音文字。");
        const next = version();
        if (next !== undefined) caret = { version: next, range: { start: end, end } };
        finish("已加入語音文字。");
      };
      message = local ? "正在裝置上聆聽…" : "瀏覽器正在聆聽…";
      render();
      recognition.start();
    } catch { finish("無法啟動語音辨識，請檢查權限或裝置。"); }
  };
  window.addEventListener("pagehide", () => finish(""));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && active) finish("已取消語音輸入。");
  });
  onLocaleChange(render);
  render();
}
