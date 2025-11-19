## Strategy C — 語義嵌入 kNN（個人 + 全域）與基線融合

目的：利用題目文本的語義嵌入，對當前題目尋找語義相近的歷史題目；一方面在「同一學生」歷史中聚合個人化表現（personal kNN），另一方面在「全域」歷史中聚合題目難度先驗（global kNN），再與 A 的基線融合。

關鍵作法：
- 句向量模型：`sentence-transformers/all-MiniLM-L6-v2`，將 `Problem` 轉成向量（L2 正規化）。
- 個人路徑（Personal kNN）：
  - 僅在該學生的訓練歷史題目中找與當前題最相近的 K 題
  - 以相似度加權其真實 `response`，得到個人化機率 `P_personal`
- 全域路徑（Global kNN）：
  - 在所有訓練題目中找 M 個相近題
  - 以相似度加權這些題目的「題目先驗」（承接 A 的 item prior），得到 `P_global_sem`
- 融合：
  - 將 `P_personal`、`P_global_sem` 與 A 的基線 `P_base` 做權重融合，輸出最終機率
- 嚴格時序：個人路徑僅使用訓練階段的學生歷史；測試階段無回饋更新。

對應程式：`src/C_semantic_knn.py`
- `build_priors(...)`：承接 A 的先驗，作為 `P_base` 與全域路徑的加權值
- 句向量建立與索引：對訓練題目去重後嵌入，測試題目逐列嵌入
- 個人/全域 kNN：`cosine_similarity` 計算相似度並做加權平均
- `main()`：輸出 `submissions/submission_C.csv`

優點與侷限：
- 優點：能跨題共享語義難度，緩解未見題/改寫題的冷啟動；與 A/B 互補。
- 侷限：效果依賴嵌入品質與相似度超參；資料少時個人路徑稀疏，需與 A 融合提升穩健性。

使用方式：
1) 準備資料於 `data/`  
2) 安裝 `sentence-transformers`  
3) 執行 `python src/C_semantic_knn.py`（可透過參數切換嵌入模型）  
   - 例：`python src/C_semantic_knn.py --model sentence-transformers/all-mpnet-base-v2 --tag mpnet`  
4) 產出 `submissions/submission_C.csv` 或 `submission_C_<tag>.csv`

驗證：
- 時序切分驗證腳本：`python src/C_validate.py --ratio 0.7 --model <model_name>`
- 預設設定下（ratio=0.7, m=20, k_personal=5, k_global=100）AUROC ≈ 0.645（Train 2547 / Val 1098）


