import { analyzeInBrowser } from "../core/analyze-in-browser";
import type { AnalysisRequest, AnalysisResponse } from "../core/types";

// Read downloaded models from Cache Storage. User text stays in this worker.
const context = self as unknown as {
  onmessage: ((event: MessageEvent<AnalysisRequest>) => void) | null;
  postMessage: (response: AnalysisResponse) => void;
};

context.onmessage = async ({ data }) => {
  try {
    context.postMessage({ id: data.id, result: await analyzeInBrowser(data.text, data.options) });
  } catch {
    context.postMessage({ id: data.id, error: "無法分析這段文字，請縮短內容後重試。" });
  }
};
