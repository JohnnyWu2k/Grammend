import type { FirebaseApp } from "firebase/app";
import {
  collection, connectFirestoreEmulator, deleteDoc, doc, getFirestore, increment, onSnapshot,
  runTransaction, setDoc, writeBatch,
  type SnapshotMetadata,
} from "firebase/firestore";
import type { AnalysisOptions } from "../core/types";
import {
  EMPTY_PREFERENCES, isCandidateReading, isCandidateWord, readSettings, validPair, type history, type Preferences,
} from "./preferences";

interface SyncState {
  loading: boolean;
  fromCache: boolean;
}

export interface CloudPreferences {
  watch: (updated: (preferences: Preferences, state: SyncState) => void, failed: () => void) => () => void;
  saveSettings: (settings: Partial<AnalysisOptions>) => Promise<void>;
  setRemember: (enabled: boolean) => Promise<void>;
  score: (key: string) => Promise<void>;
  removeChoices: (rows: ReturnType<typeof history>) => Promise<void>;
  watchGeminiCommands: (updated: (commands: string[]) => void, failed: () => void) => () => void;
  saveGeminiCommand: (index: number, instruction: string) => Promise<void>;
  importGeminiCommands: (commands: readonly string[]) => Promise<void>;
}

export function createPreferencesStore(app: FirebaseApp, emulated: boolean): (uid: string) => CloudPreferences {
  const database = getFirestore(app);
  if (emulated) connectFirestoreEmulator(database, "127.0.0.1", 8080);
  return (uid) => {
    const settingsDoc = doc(database, "users", uid);
    const candidatesCollection = collection(settingsDoc, "candidatePreferences");
    const scores = collection(settingsDoc, "choiceScores");
    const commandCollection = collection(settingsDoc, "geminiCommands");
    const commandSlots = ["1", "2", "3"].map((id) => doc(commandCollection, id));
    return {
      watch(updated, failed) {
        let preferences = EMPTY_PREFERENCES;
        const states = new Map<string, SnapshotMetadata>();
        const publish = () => {
          const metadata = [...states.values()];
          updated(preferences, {
            loading: states.size < 3,
            fromCache: metadata.some((state) => state.fromCache),
          });
        };
        const stopSettings = onSnapshot(settingsDoc, { includeMetadataChanges: true }, (snapshot) => {
          preferences = { ...preferences, settings: readSettings(snapshot.data()), remember: snapshot.data()?.rememberChoices === true };
          states.set("settings", snapshot.metadata);
          publish();
        }, failed);
        const stopCandidates = onSnapshot(candidatesCollection, { includeMetadataChanges: true }, (snapshot) => {
          const candidates = new Map<string, string>();
          for (const item of snapshot.docs) {
            const { word } = item.data();
            if (isCandidateReading(item.id) && isCandidateWord(word)) candidates.set(item.id, word);
          }
          preferences = { ...preferences, candidates };
          states.set("candidates", snapshot.metadata);
          publish();
        }, failed);
        const stopScores = onSnapshot(scores, { includeMetadataChanges: true }, snapshot => {
          const counts = new Map<string, number>();
          for (const entry of snapshot.docs) {
            const { count } = entry.data();
            if (validPair(entry.id) && Number.isSafeInteger(count) && count > 0) counts.set(entry.id, count);
          }
          preferences = { ...preferences, scores: counts };
          states.set("scores", snapshot.metadata);
          publish();
        }, failed);
        return () => {
          stopScores();
          stopSettings();
          stopCandidates();
        };
      },
      saveSettings: (settings) => setDoc(settingsDoc, settings, { merge: true }),
      setRemember: enabled => setDoc(settingsDoc, { rememberChoices: enabled }, { merge: true }),
      score: key => setDoc(doc(scores, key), { count: increment(1) }, { merge: true }),
      async removeChoices(rows) {
        // An entry can represent both a historical reading and a new score.
        for (let i = 0; i < rows.length; i += 200) {
          const batch = writeBatch(database);
          for (const row of rows.slice(i, i + 200)) {
            if (row.count) batch.delete(doc(scores, row.key));
            if (row.legacy) batch.delete(doc(candidatesCollection, row.cue));
          }
          await batch.commit();
        }
      },
      watchGeminiCommands(updated, failed) {
        return onSnapshot(commandCollection, { includeMetadataChanges: true }, (snapshot) => {
          if (snapshot.metadata.fromCache || snapshot.metadata.hasPendingWrites) return;
          const instructions = new Map(snapshot.docs.map((entry) => [entry.id, entry.data().instruction]));
          updated(commandSlots.map(({ id }) => {
            const instruction = instructions.get(id);
            return typeof instruction === "string" ? instruction : "";
          }));
        }, failed);
      },
      saveGeminiCommand(index, instruction) {
        const slot = commandSlots[index]!;
        return instruction ? setDoc(slot, { instruction }) : deleteDoc(slot);
      },
      importGeminiCommands(instructions) {
        return runTransaction(database, async (transaction) => {
          const current = await Promise.all(commandSlots.map((slot) => transaction.get(slot)));
          for (const [index, slot] of current.entries()) {
            const instruction = instructions[index];
            if (!slot.exists() && instruction) transaction.set(slot.ref, { instruction });
          }
        });
      },
    };
  };
}
