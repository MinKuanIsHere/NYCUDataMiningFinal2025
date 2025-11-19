## Strategy A — 全域先驗（題目/類別/概念難度）

目的：用訓練資料估計各「題目」「類別」「概念」的歷史正確率，作為穩健的難度先驗；在測試時融合可用先驗並回退到全域平均。

關鍵作法：
- 以 m-estimate 平滑避免資料量小的題目過度自信：
  - \(\hat{p} = (correct + m \cdot \mu) / (count + m)\)，其中 \(\mu\) 為整體正確率，m 為平滑強度。
- 回退策略：
  - 題目先驗缺失 → 用類別/概念先驗均值
  - 再缺 → 回退全域平均 \(\mu\)
- 嚴格時序：先驗只以訓練集計算；測試階段不使用任何回饋。

對應程式：`src/A_baseline.py`
- `build_priors(...)`：計算題目/類別/概念的平滑先驗
- `combine_probs(...)`：融合可用先驗與回退
- `main()`：讀取 `data/train.csv` 與 `data/test.csv`，輸出 `submissions/submission_A.csv`

優點與侷限：
- 優點：穩定、快速、避免過擬合；對冷啟動具回退保護。
- 侷限：不考慮學生個別化與時序學習軌跡。

使用方式：
1) 準備資料於 `data/`  
2) 執行 `python src/A_baseline.py`  
3) 產出 `submissions/submission_A.csv`

驗證：
- 時序切分驗證腳本：`python src/A_validate.py --ratio 0.7`
- 預設設定下（ratio=0.7, m=20）AUROC ≈ 0.589（Train 2547 / Val 1098）


