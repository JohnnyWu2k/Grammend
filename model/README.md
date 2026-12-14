# 繁中同音字校正

這三個版本可在本機離線比較。網站建置時會準備雜湊驗證過的量化 BERT。使用者可在設定中下載並啟用注音轉換、中文模型及英文模型。注音與中文共用中文 BERT，英文使用獨立的 BERT Base Uncased。

| 版本 | 用途 | 入口 |
|---|---|---|
| [500 萬句](mandarin5m/README.md) | 合併兩套詞頻表的候選分數 | `bun model/mandarin5m/suggest.ts '這份報告需要重心檢查。'` |
| [口語](spoken/README.md) | 加入生活對話詞頻，保護原本就常見的搭配 | `bun model/spoken/suggest.ts '請問附近有地鐵戰嗎？'` |
| [綜合](balanced/README.md) | 以中文 BERT 和同一套排序器處理日常與專業用語 | 依該目錄說明準備快取，再執行 `predict.py` |

前兩個版本的校對範例從倉庫根目錄執行。重建依序需要 500 萬句、口語和綜合版的資料。輸入與模型快取存放於 `model/.corpus/`，不提交到 Git。早期實驗和來源清單見 [b4d4a3d 的訓練紀錄](https://github.com/JohnnyWu2k/Grammend/tree/b4d4a3d95c1ad643e6c8ea70919d5e5d82ceedcd/model)。

從倉庫根目錄驗證兩套詞頻模型和網站相容性。

```sh
bun run check
bun test ./model/mandarin5m/verify.test.ts ./model/spoken/spoken.test.ts
bun run build
```


## 英文瀏覽器抽測

[英文測試組](english-holdout.tsv) 每行依序為輸入、正確句，以 Tab 分隔。前 100 行是 50 對手寫錯句和對應原句，另有 10 句正確對照。用自動模式、關閉中英間距、開啟三個本機模型。任一建議的第一候選單獨套用後完全還原整句即命中，含需確認的建議。正確句出現任何建議即計一次誤報。

首次比較以既有規則及詞頻模型為基準，對照加入 BERT 後的 Chromium 背景執行緒。兩者都命中 40/50，誤報從 2/60 降到 1/60。這是小型回歸測試，無法估算一般使用者的整體準確率。
