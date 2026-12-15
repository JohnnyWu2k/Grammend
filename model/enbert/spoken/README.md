# 日常口語配對訓練

本輪凍結英文 BERT、既有文法分類器與 [paired 排序器](../paired/README.md)。新排序器針對日常對話中的修改與保留作判斷，再與既有排序器的對數分數加權。網站不載入此實驗模型。

## 語料與分割

- [Taskmaster-1](https://github.com/google-research-datasets/Taskmaster/tree/master/TM-1-2019) 的雙人任務口說逐字稿由 Google LLC 的 Bill Byrne、Karthik Krishnamoorthi、Chinnadhurai Sankar、Arvind Neelakantan、Amit Dubey、Kyu-Young Kim、Andy Cedilnik 提供，採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。參考 Byrne 等人 2019 年的論文《Taskmaster-1: Toward a Realistic and Diverse Dialog Dataset》。取電影訂票、餐廳、叫車、披薩與汽車維修 3,378 段，咖啡訂購另外保留 350 段做開發。
- [Taskmaster-2](https://github.com/google-research-datasets/Taskmaster/tree/master/TM-2-2020) 由 Google LLC 的 Bill Byrne、Karthik Krishnamoorthi、Saravanan Ganesh、Amit Dubey、Kyu-Young Kim、Andy Cedilnik 提供，採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。只用飯店場景 500 段做獨立測試。這些服務情境有特定任務，不能代表所有自然聊天。
- 另自寫 12 組訓練模板共 72 段，補朋友、家庭、學校、旅行、電話、購物與工作等情境。獨立口語保留檢查另寫 30 句，包含不同英語變體、縮寫和省略。掃描器會跳過部分縮寫及大寫詞，因此低標記率不能證明完全理解口語。
- 每段來源對話最多取一筆，可連接相鄰兩輪，正規化引號並排除含數字、網址等字串。按對話 ID、來源場景、模板分組，排除重複句與跨分割完全相同的掃描視窗。不同對話仍可能有相似表達。另取 1,350 組 EWT 輔助訓練，來源見上層說明。新增排序器實際使用的 4,800 組配對中，對話占 71.875%。既有凍結模型的歷史訓練資料另計。

[資料清單](data.json) 記錄來源與雜湊。所有錯誤均用程式注入，包括詞形、時態、助動詞、近音詞與拼字。原句同時用於學習保留原文。自動詞典標籤可能混淆一般動詞與助動詞，也可能產生語法仍成立的替代句。僅提交程式、權重與統計，不上傳原始逐字稿。

## 重現

完成 paired 流程後，在 model/enbert 執行以下命令。下載的語料必須符合 corpus.py 的 SHA-256。

```sh
bash spoken/run.sh
python -m spoken.suggest "I'm gonna get a cab." "You coming?"
```

評分仍採原先 EWT 1,149 對全句盲掃，凍結的同一組 review 門檻需要首選還原至少 1,092 句且原句標記至多 34 句。另列 GUM 及口語評估。GUM 僅供非商業研究，來源與許可見 [specialists](../specialists/README.md)。

## 首輪實驗

[開發紀錄](development.json) 比較三組提升樹設定與四個混合權重。44,287 筆口語候選與 22,841 筆書面候選共同訓練。每組先在 EWT 開發集以最多 35 句標記選門檻。模型選擇優先保留口語開發集標記不超過 10 句者，再依兩組開發命中總數、嚴格命中總數及標記量排序。選中的新模型採 160 輪、15 個葉節點上限、正例三倍權重，與 paired 各占一半。EWT 開發命中由 990 增至 996，咖啡對話由 272 增至 280。

| 固定評估 | paired 命中 | 新版命中 | paired 原句標記 | 新版原句標記 |
| --- | ---: | ---: | ---: | ---: |
| EWT 1,149 對 | 924 | 942 | 27 | 32 |
| GUM 520 對 | 287 | 320 | 8 | 9 |
| 飯店對話 500 對 | 411 | 422 | 4 | 5 |

[測試紀錄](report.json) 顯示首選命中提升，原句標記也增加。30 句口語保留檢查沒有收到修改建議，樣本很小。尚未達到合併門檻。下一輪可延續本機特徵快取，優先針對開發集的人稱、時態和助動詞進行分組校準。切勿將飯店對話當作調參資料。
