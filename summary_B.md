## Strategy B — 學生滾動特徵 + 輕量分類器

目的：沿每位學生的時間序，維護可線上更新的學習狀態（累積正確率、近期表現、EWMA 等），以輕量模型（Logistic/LightGBM）輸出機率；兼顧個人化與時序性。

關鍵作法：
- 線上特徵（僅用「當下之前」資訊）：
  - 累積：作答數 `stu_count`、累積正確率 `stu_acc`（Laplace 平滑）
  - 近期：`recent3/5`（最近 K 題平均）
  - 平滑：`ewma` 指數衰退平均（λ≈0.3）
  - 先驗作特徵：題目/類別/概念的平滑先驗（承接 A）
- 訓練：對訓練集逐學生、逐互動生成「更新前」特徵，再用真實 `response` 更新狀態。
- 測試：以「訓練聚合」作為學生初始狀態，不使用任何測試回饋（避免洩漏）。

對應程式：`src/B_rolling.py`
- `build_priors(...)`：承接 A 的平滑先驗（作為特徵）
- `build_online_features_train(...)`：生成訓練滾動特徵並更新狀態
- `seed_student_states_from_train(...)`：以訓練聚合作為測試初始
- `build_features_test(...)`：生成測試特徵（無回饋更新）
- `main()`：訓練 Logistic，輸出 `submissions/submission_B.csv`

優點與侷限：
- 優點：輕量、解釋性佳、能捕捉個人化時序變化；小數據友善。
- 侷限：對題目語義不敏感，遇到新題型多倚賴先驗支撐。

使用方式：
1) 準備資料於 `data/`  
2) 安裝 `scikit-learn`  
3) 執行 `python src/B_rolling.py`  
4) 產出 `submissions/submission_B.csv`

驗證：
- 時序切分驗證腳本：`python src/B_validate.py --ratio 0.7`
- 預設設定下（ratio=0.7, m=20）AUROC ≈ 0.555（Train 2547 / Val 1098）


