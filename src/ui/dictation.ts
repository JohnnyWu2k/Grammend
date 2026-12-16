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

// SpeechRecognition takes one locale per session. Auto uses the draft,
// never audio or a remote language detection service.
export function dictationLanguage(choice: string, text: string, ui: string) {
  if (choice === "zh-TW" || choice === "en-US") return choice;
  const zh = text.match(/\p{Script=Han}|[ㄅ-ㄩ]+/gu)?.length ?? 0;
  const en = text.match(/[A-Za-z]+(?:['’-][A-Za-z]+)*/g)?.length ?? 0;
  if (zh === en) return /^en(?:-|$)/i.test(ui) ? "en-US" : "zh-TW";
  return zh > en ? "zh-TW" : "en-US";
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
  const hint = document.querySelector<HTMLElement>("#speech-hint")!;
  let locale = "";
  // Consent lasts only for this page and locale. A local session clears it.
  let browserConsent = "";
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
  language.addEventListener("pointerdown", remember);
  editor.addEventListener("input", () => { caret = undefined; });

  function render() {
    const name = t(locale === "en-US" ? "英文" : "中文");
    status.textContent = t(message, { language: name });
    hint.hidden = language.value !== "auto" || !!message;
    mic.setAttribute("aria-pressed", String(!!active));
    mic.classList.toggle("listening", !!active);
    mic.querySelector("span")!.textContent = t(active ? "停止輸入" : "語音輸入");
    mic.disabled = finishing;
    language.disabled = !!active;
    cancel.hidden = !active && panel.hidden && !pending;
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

  function resolveLanguage() {
    return dictationLanguage(language.value, editor.value, document.documentElement.lang || navigator.language);
  }

  async function requestStart() {
    const attempt = ++probe;
    const originalVersion = version();
    if (originalVersion === undefined) return finish("請先完成目前的輸入。");
    locale = resolveLanguage();
    let local = false;
    if (Engine?.available && "processLocally" in Engine.prototype) {
      pending = true;
      message = "檢查中…";
      render();
      try {
        const availability = await Promise.race([
          Engine.available({ langs: [locale], processLocally: true }),
          new Promise(resolve => setTimeout(resolve, 4000)),
        ]);
        local = availability === "available";
      } catch { /* The browser mode still requires explicit consent. */ }
      if (attempt !== probe) return;
      pending = false;
    }
    if (originalVersion !== version() || locale !== resolveLanguage()) return finish("已取消語音輸入。");
    if (local) browserConsent = "";
    if (local || browserConsent === locale) return begin(local);
    panel.hidden = false;
    message = "使用瀏覽器辨識{language}";
    render();
    panel.scrollIntoView({ block: "nearest" });
    start.focus({ preventScroll: true });
  }

  language.onchange = () => {
    if (!active) finish("");
  };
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
    if (pending || !panel.hidden) return finish("");
    editor.blur();
    if (!Engine || !window.isSecureContext) return finish("此瀏覽器或連線不支援語音輸入。");
    void requestStart();
  };
  start.onclick = () => {
    if (pending || active || panel.hidden) return;
    if (locale !== resolveLanguage()) return finish("已取消語音輸入。");
    panel.hidden = true;
    mic.focus({ preventScroll: true });
    begin(false);
  };

  function begin(local: boolean) {
    if (!Engine) return;
    const v = version();
    if (v === undefined) return finish("請先完成目前的輸入。");
    const text = editor.value;
    const range = caret?.version === v ? caret.range : { start: text.length, end: text.length };
    let transcript = "";
    try {
      const recognition = new Engine();
      recognition.lang = locale;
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
        if (recognition !== active) return;
        if (event.error === "not-allowed" || event.error === "service-not-allowed") browserConsent = "";
        finish(errors[event.error] ?? "無法辨識語音，請重試。");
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
      message = local ? "裝置辨識中・{language}" : "瀏覽器辨識中・{language}";
      render();
      if (!local) browserConsent = locale;
      recognition.start();
    } catch {
      browserConsent = "";
      finish("無法啟動語音辨識，請檢查權限或裝置。");
    }
  }
  window.addEventListener("pagehide", () => finish(""));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (active || pending || !panel.hidden)) finish("已取消語音輸入。");
  });
  onLocaleChange(render);
  render();
}
