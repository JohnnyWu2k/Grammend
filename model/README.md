# 繁中同音字校正

這三個版本可在本機離線比較。網站仍使用既有的選用模型，建置流程不會下載 BERT，也不會把實驗資料放進 Firebase Hosting。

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
