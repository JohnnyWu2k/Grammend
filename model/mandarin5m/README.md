# 500 萬句華語上下文模型

這是供繁中同音字實驗使用的 ZH01 詞頻模型。從本目錄執行以下指令即可搭配既有模型進行校對。網站預設權重與載入路徑維持原樣。

```sh
bun suggest.ts '這份報告需要重心檢查。'
bun test ./verify.test.ts
sha256sum -c checksums.sha256
```

## 資料

從公開快照取樣，排除過短、非中文比例過高及有標記殘留的句子，以 OpenCC s2twp 轉成臺灣繁體。對正規化後的漢字序列去重，跨組排除同句，訓練 5,000,000 句。無須生成句填補。這是本輪總數，部分語料與歷次訓練可能重疊。自動過濾無法排除所有不自然的句子、相近改寫及繁簡轉換錯誤。

|來源及作者索引|訓練句數|分組單位|
|---|---:|---|
|[中文維基百科](https://huggingface.co/datasets/wikimedia/wikipedia/tree/5428a5d9ebb8d68732fc1227ebc5e8d5cec28592/20231101.zh)，[條目與歷史](https://zh.wikipedia.org/?curid=ID)，CC BY-SA 3.0 / GFDL|4,837,642|頁面 ID|
|[Tatoeba](https://tatoeba.org/en/sentences/show/ID)，[貢獻者與授權](https://tatoeba.org/en/terms_of_use)，CC BY 2.0 FR 或 CC0|71,052|貢獻者|
|[中文維基新聞](https://zh.wikinews.org/w/index.php?oldid=ID)，[作者歷史與 CC BY 4.0](https://zh.wikinews.org/wiki/Wikinews:版權資訊)|59,889|修訂 ID|
|[Global Voices](https://globalvoices.org/about/republish/)，OPUS 2018Q4，見文章署名與個別條款|31,417|原文文件|

[sources.tsv.gz](sources.tsv.gz) 依序列出來源 ID 和訓練句數。Tatoeba 含使用者名稱，Global Voices 為 OPUS 原文路徑，其他為上表所列 ID。OPUS 引用 J. Tiedemann, Parallel Data, Tools and Interfaces in OPUS, LREC 2012。原文、測試句及下載快取保留在本機。百科比例 96.75%，無法代表臺灣日常用字分布。[audit.json](audit.json) 列出教育、科技、醫療、生活等 12 類關鍵字命中句數，類別可重疊，僅作覆蓋範圍抽查。

## 訓練與比較

固定 b4d4a3d 的同音群、排序器與信心樹，從全部訓練句重新統計連續漢字。保留最高頻的 160 萬二字、480 萬三字搭配，格式沿用原有量化對數頻率。基準是分支原模型。組合方法取舊模型 25% 和本輪模型 75% 的信心分數，缺少候選或低於 -3 的分數以 -3 計，門檻 0.65。每個位置僅取第一順位，仍需使用者確認。開發集比較不同權重及門檻，在原句標記和錯句額外建議總數不增加下最大化命中數。維基新聞保留部分只供開發。測試集未參與本輪調參。

|保留題組|同音錯句還原（舊 → 組合）|原句被標記|錯句額外建議|
|---|---:|---:|---:|
|Tatoeba|2,215 → 2,364 / 2,932|8 → 7 / 3,000|25 → 32|
|Global Voices|2,517 → 2,617 / 2,957|11 → 11 / 2,974|22 → 27|
|維基百科|2,364 → 2,563 / 2,999|58 → 34 / 3,000|72 → 47|
|合計|7,096 → 7,544 / 8,888|77 → 52 / 8,974|119 → 106|

沿用 wiki/benchmark.ts 的固定同音替換，若其中一項首選能單獨還原整句即命中。未修改原句標記只是誤報近似值。結果僅限模型層，不能視為實際使用者輸入正確率。單獨使用新詞頻表時還原 7,452 句，標記 40 句。詳見 [evaluation.json](evaluation.json)。

## 重建

使用 Python 3.11 以上、OpenCC 1.4.2、PyArrow 26.0.1、g++ C++17、Bun 1.4.4。先將下列公開快照放在快取目錄，再執行 `bash reproduce.sh /path/to/cache`。維基百科六個分片由指令下載。其他來源的浮動網址可能已更新，須與 extras.py 內的 SHA-256 相符。重建後會核對 corpus.json 的語料摘要與產物校驗碼。

- [cmn.bz2](https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences_detailed.tsv.bz2)
- [gv.zip](https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/moses/en-zht.txt.zip)
- [news.bz2](https://dumps.wikimedia.org/zhwikinews/latest/zhwikinews-latest-pages-articles.xml.bz2)
