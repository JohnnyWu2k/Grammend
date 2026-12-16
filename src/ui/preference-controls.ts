import { t, onLocaleChange } from "./locale";
import type { AnalysisOptions } from "../core/types";
import type { AccountSession, connectAccount } from "./firebase-account";
import {
  EMPTY_PREFERENCES, PREFERENCES_KEY, exportChoices, history, validPair,
  readGuestPreferences, storeGuestPreferences, type Preferences,
} from "./preferences";

const SYNC_PAUSED = "grammend.preferences-sync-paused.v1";

export function mountPreferences(
  root: HTMLElement,
  accountButton: HTMLButtonElement,
  onChange: (preferences: Preferences, reset?: boolean) => void,
  notify: (message: string) => void,
  onAccount: (account?: AccountSession) => void,
) {
  const status = root.querySelector("#account-status")!;
  const sync = root.querySelector<HTMLInputElement>("#sync-preferences")!;
  const list = root.querySelector("#candidate-preference-list")!;
  const empty = root.querySelector<HTMLParagraphElement>("#candidate-preference-empty")!;
  const remember = root.querySelector<HTMLInputElement>("#remember-choices")!;
  const all = root.querySelector<HTMLInputElement>("#history-all")!;
  const remove = root.querySelector<HTMLButtonElement>("#history-delete")!;
  const download = root.querySelector<HTMLButtonElement>("#history-export")!;
  const tools = root.querySelector<HTMLElement>("#history-tools")!;
  const selected = new Set<string>();
  let displayed = EMPTY_PREFERENCES;
  let rows: ReturnType<typeof history> = [];
  let loading = false;
  let guest = readGuestPreferences();
  let account: Awaited<ReturnType<typeof connectAccount>> | undefined;
  let session: AccountSession | undefined;
  let stopWatching: (() => void) | undefined;
  let waitingForAuth = true;
  let changingAccount = false;
  let syncFailed = false;
  let syncStatus = "";
  let guestStatus = "訪客模式：偏好儲存在此瀏覽器。";
  let pendingWrites = 0;
  let preferenceScope = 0;
  let syncPaused = false;
  try { syncPaused = localStorage.getItem(SYNC_PAUSED) === "1"; } catch { /* Storage is optional. */ }

  function publish(value: Preferences, reset = false): void {
    if (reset) selected.clear();
    displayed = value;
    onChange(value, reset);
    renderCandidates();
  }

  function renderSelection() {
    all.checked = !!rows.length && selected.size === rows.length;
    all.indeterminate = !!selected.size && !all.checked;
    remove.disabled = !selected.size || loading || syncFailed;
    remove.textContent = t("刪除（{count}）", { count: selected.size });
  }

  function renderCandidates(): void {
    remember.checked = displayed.remember;
    remember.disabled = loading || syncFailed;
    download.disabled = loading || syncFailed;
    rows = history(displayed);
    const keys = new Set(rows.map(row => row.key));
    for (const key of selected) if (!keys.has(key)) selected.delete(key);
    root.querySelector("#history-count")!.textContent = String(rows.length);
    root.querySelector<HTMLElement>("#history-legacy")!.hidden = !rows.some(row => !row.count);
    empty.hidden = rows.length > 0;
    tools.hidden = !rows.length;
    list.replaceChildren(...rows.map(({ key, cue, word, count }) => {
      const item = document.createElement("li");
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = selected.has(key);
      box.onchange = () => {
        if (box.checked) selected.add(key);
        else selected.delete(key);
        renderSelection();
      };
      const score = document.createElement("small");
      score.textContent = count ? t("{count} 次", { count }) : t("舊版");
      const pair = document.createElement("span");
      pair.textContent = cue + " → " + word;
      label.append(box, pair, score);
      item.append(label);
      return item;
    }));
    renderSelection();
  }

  all.onchange = () => {
    selected.clear();
    if (all.checked) for (const row of rows) selected.add(row.key);
    for (const box of list.querySelectorAll("input")) box.checked = all.checked;
    renderSelection();
  };
  download.onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([exportChoices(displayed)], { type: "text/csv;charset=utf-8" }));
    link.download = "grammend-choices.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  };
  remove.onclick = () => {
    const chosen = rows.filter(row => selected.has(row.key));
    if (!chosen.length || !confirm(t("確定刪除選取的 {count} 筆用字紀錄？", { count: chosen.length }))) return;
    if (session && !syncPaused) saveCloud(current => current.removeChoices(chosen));
    else updateGuest(current => {
      const scores = new Map(current.scores);
      const candidates = new Map(current.candidates);
      for (const row of chosen) {
        scores.delete(row.key);
        if (row.legacy) candidates.delete(row.cue);
      }
      return { ...current, scores, candidates };
    });
  };
  remember.onchange = () => {
    const enabled = remember.checked;
    if (session && !syncPaused) saveCloud(current => current.setRemember(enabled));
    else updateGuest(current => ({ ...current, remember: enabled }));
  };

  function renderAccount(): void {
    accountButton.disabled = !account || waitingForAuth || changingAccount;
    accountButton.textContent = session ? t("登出") : t("Google 登入");
    sync.disabled = !session;
    sync.checked = !!session && !syncPaused;
  }

  function renderSync(): void {
    if (!session) return;
    const message = syncPaused ? "已暫停此瀏覽器的偏好同步。"
      : syncFailed ? "無法讀取雲端偏好，請重新整理後再試。"
      : pendingWrites > 0 ? "等待同步…" : syncStatus;
    const label = `${session.name} · ${t(message)}`;
    if (status.textContent !== label) status.textContent = label;
  }

  function startSession(next?: AccountSession): void {
    const wasSignedIn = session !== undefined;
    session = next;
    onAccount(next);
    waitingForAuth = false;
    renderAccount();
    usePreferences(wasSignedIn);
  }

  function usePreferences(reset: boolean): void {
    const next = session;
    stopWatching?.();
    stopWatching = undefined;
    syncFailed = false;
    loading = !!next && !syncPaused;
    pendingWrites = 0;
    const scope = ++preferenceScope;
    if (!next || syncPaused) {
      if (next) renderSync();
      else setGuestStatus("訪客模式：偏好儲存在此瀏覽器。");
      publish(guest, reset);
      return;
    }
    syncStatus = "正在讀取偏好…";
    renderSync();
    publish(EMPTY_PREFERENCES, true);
    stopWatching = next.watch((value, sync) => {
      if (scope !== preferenceScope || syncFailed) return;
      loading = sync.loading;
      syncStatus = sync.loading ? "正在讀取偏好…"
        : sync.fromCache ? "目前無法連線，同步確認中" : "偏好已同步";
      renderSync();
      publish(value);
    }, () => {
      if (scope !== preferenceScope) return;
      syncFailed = true;
      publish(EMPTY_PREFERENCES, true);
      renderSync();
    });
  }

  function updateGuest(update: (current: Preferences) => Preferences): void {
    guest = update(guest);
    try {
      storeGuestPreferences(guest);
    } catch {
      notify(t("瀏覽器無法儲存設定，本次開啟期間仍可使用。"));
    }
    publish(guest);
  }

  function saveCloud(write: (current: AccountSession) => Promise<void>): void {
    const current = session;
    if (!current) return;
    if (syncFailed) {
      notify(t("雲端偏好目前無法儲存，請重新整理後再試。"));
      return;
    }
    const scope = preferenceScope;
    pendingWrites++;
    renderSync();
    void write(current).catch(() => {
      if (scope !== preferenceScope) return;
      notify(t("未能儲存雲端偏好，請再試一次。"));
    }).finally(() => {
      if (scope !== preferenceScope) return;
      pendingWrites--;
      renderSync();
    });
  }

  sync.addEventListener("change", () => {
    if (!session) return;
    syncPaused = !sync.checked;
    try {
      if (syncPaused) localStorage.setItem(SYNC_PAUSED, "1");
      else localStorage.removeItem(SYNC_PAUSED);
    } catch {
      notify(t("瀏覽器無法儲存設定，本次開啟期間仍可使用。"));
    }
    usePreferences(true);
  });

  accountButton.addEventListener("click", async () => {
    if (!account || waitingForAuth || changingAccount) return;
    changingAccount = true;
    renderAccount();
    try {
      if (session) await account.signOut();
      else await account.signIn();
    } catch (error) {
      const code = error instanceof Error && "code" in error ? error.code : undefined;
      if (code === "auth/popup-blocked") notify(t("瀏覽器封鎖了登入視窗，請允許彈出視窗後再試。"));
      else if (code !== "auth/popup-closed-by-user") notify(session ? t("登出失敗，請再試一次。") : t("Google 登入失敗，請再試一次。"));
    } finally {
      changingAccount = false;
      renderAccount();
    }
  });
  window.addEventListener("storage", (event) => {
    if (event.key === PREFERENCES_KEY || event.key === null) {
      guest = readGuestPreferences();
      if (!session || syncPaused) publish(guest);
    }
    if (event.key === SYNC_PAUSED || event.key === null) {
      const paused = event.newValue === "1";
      if (syncPaused === paused) return;
      syncPaused = paused;
      renderAccount();
      if (session) usePreferences(true);
    }
  });

  function setGuestStatus(message: string): void {
    guestStatus = message;
    status.textContent = t(message);
  }

  onLocaleChange(() => {
    renderAccount();
    if (session) renderSync();
    else status.textContent = t(guestStatus);
    renderCandidates();
  });
  renderAccount();
  publish(guest, true);
  if (import.meta.env.DEV && import.meta.env.VITE_USE_FIREBASE_EMULATORS !== "true") {
    setGuestStatus("本機訪客模式：偏好儲存在此瀏覽器。");
    accountButton.hidden = true;
  } else {
    setGuestStatus("正在檢查登入狀態…");
    void import("./firebase-account").then(({ connectAccount }) => connectAccount(startSession)).then((client) => {
      account = client;
      renderAccount();
    }).catch(() => {
      setGuestStatus("Google 登入暫時無法使用。訪客偏好仍會儲存在此瀏覽器。");
    });
  }

  return {
    saveSettings(settings: Partial<AnalysisOptions>) {
      if (session && !syncPaused) saveCloud((current) => current.saveSettings(settings));
      else updateGuest((current) => ({ ...current, settings: { ...current.settings, ...settings } }));
    },
    score(key: string) {
      if (loading || syncFailed || !displayed.remember || !validPair(key)) return;
      if (session && !syncPaused) saveCloud(current => current.score(key));
      else updateGuest(current => {
        const scores = new Map(current.scores);
        scores.set(key, (scores.get(key) ?? 0) + 1);
        return { ...current, scores };
      });
    },
  };
}
