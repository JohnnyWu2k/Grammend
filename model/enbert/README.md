# 英文 BERT 校正實驗

這是離線訓練版本。網站仍使用原有英文模型。新模型的首選在人工加入錯字的測試中有改善，但仍有不少額外建議，建議先保留人工確認。

## 模型與資料

- 基底使用專案已驗證的 [Xenova BERT Base Uncased](https://huggingface.co/Xenova/bert-base-uncased/tree/ab680a327acc2d9c3bd279ffb1cd43454181f743)，來源及 Apache 2.0 授權見 [模型聲明](../../public/ai-models-license.txt)。
- [UD English EWT r2.16](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.16) 的英文網路文本及標註依 [CC BY-SA 4.0](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.16/LICENSE.txt) 使用。另查詢 [美式及英式 Hunspell 字典](https://github.com/wooorm/dictionaries/tree/main/dictionaries) 判斷罕見拼字。資料留在本機，雜湊見 sources.sha256。
- 沿用 EWT 官方分割，排除重複原句及先前手寫題，固定亂數種子 35213。每個合適句子加入一個拼字、動詞形式或易混淆字錯誤。拼字取自詞庫內的字，替換、刪除、重複或交換字母產生詞庫外的字。這種測法可能高估自然錯字的表現。部分替換可以有其他合理解讀，未改網路原文也可能帶有拼字錯誤。
- 8,278 筆訓練句排除一個與保留資料相同的遮罩視窗。5,574 筆有多個候選可供比較。編碼器固定，使用遮罩位置的 768 維隱藏向量訓練輸出層增量，依詞形共用 53 組權重。以候選交叉熵和 L2 正則化訓練，依 1,224 筆開發集比較原模型與 6 個正則化強度。最終選擇 L2 係數 1000。adapter.npy 為增量矩陣。
- gate.json 為 75 棵深度最多 3 的梯度提升樹。8,005 筆接受及 1,680 筆拒絕例子來自訓練集。特徵含遮罩分數差、字形和詞典資訊。用開發集挑門檻後固定權重及門檻，雜湊見 frozen.sha256。手寫題及測試集均不參與門檻選擇。

## 獨立測試

每組包含 1,149 個錯句和對應的 1,149 個原句。命中代表至少一個位置的第一候選能單獨還原原句。嚴格命中還要求沒有其他建議。原句標記計算未加入錯字時出現任何建議的句數。整句掃描只讀取輸入字串，逐一檢查符合條件的小寫英文詞。全部列出仍須候選排名高過原字。

| 模式 | 首選命中 | 嚴格命中 | 原句標記 |
|---|---:|---:|---:|
| 原始 BERT 全部列出 | 1093 | 827 | 301 |
| 新版全部列出 | 1098 | 844 | 297 |
| 新版優先找錯 | 1065 | 981 | 111 |
| 原始 BERT 審閱模式 | 1010 | 942 | 85 |
| 新版審閱模式 | 1052 | 984 | 92 |
| 新版保守模式 | 454 | 450 | 17 |

優先找錯和審閱模式分別在開發集原句標記率不超過 10% 時最大化命中和嚴格命中。保守模式在開發集原句標記率不超過 2% 時最大化嚴格命中。審閱模式的 550 個拼字、415 個動詞、184 個易混淆詞分別命中 528、344、180 題。完整分類見 [test.json](test.json)。已知錯字位置的結果只作診斷。

這組比較使用相同的候選產生器與快取的量化 BERT 隱藏向量，並未執行編輯器規則。批次量化與單句推論的數值可能略有不同。另將實際匯出的 ONNX 配合現有英文規則與本機候選模型重測[舊手寫題](../english-holdout.tsv)。命中由 40/50 增至 47/50，嚴格命中由 40 增至 46，原句標記由 1/60 增至 4/60。手寫題已公開，僅作回歸檢查。

## 重現

倉庫根目錄執行 `bun install --frozen-lockfile` 和 `bun run models:prepare`，再從本目錄以 Python 3.12 執行下列指令。輸入與匯出的 ONNX 存於 ../.corpus/enbert。下載來源若有變更，請確認雜湊，勿直接覆寫。不同 CPU 或線性代數庫可能影響浮點數及權重雜湊。

```sh
python -m pip install -r requirements.txt
bash fetch.sh
bash run.sh
python suggest.py "The manager had write a report."
```

只要重新匯出已訓練的權重，準備好套件、基底及字典後可用 `python prepare.py`、`python encode.py dev`、`python export.py`。完整重訓後若未變更資料及編碼方法，可用 `bash run.sh --reuse-encodings` 重跑輸出層訓練及驗證。
