# Plan for Final Project (Knowledge Tracing)

本計畫將以循序漸進的方式完成 A/B/C 三個策略，並建立可重現的管線（資料讀取 → 訓練/推論 → 產出提交檔 → 報告撰寫）。以下為分階段待辦與進度追蹤。

## Phase 0 — 基礎環境與結構
- [x] 調整 `docker-compose.yml` 與 `Dockerfile`（GPU、快取、對應埠）
- [x] 將 `requirments.txt` 更名為 `requirements.txt` 並補齊套件
- [x] 建立專案結構：`data/`, `src/`, `submissions/`, `docs/`

## Phase 1 — 資料理解與檢查
- [x] 檢查 `train.csv`/`test.csv` 欄位一致性與缺失值
- [x] 基本統計：整體正確率、類別/概念分佈
- [x] 針對學生的時序排序確認（每位學生 `interaction_id` 遞增）

## Phase 2 — 策略 A：全域先驗（Baseline）
- [x] 在 `src/A_baseline.py` 完成「題目/類別/概念」先驗（m-estimate 平滑）
- [x] 設計回退策略（題目→類別/概念→全域平均）
- [x] 產生 `submission_A.csv`
- [x] 撰寫 `summary_A.md`（方法與假設、優缺點、如何執行）

## Phase 3 — 策略 B：學生滾動特徵 + 輕量模型
- [x] 在 `src/B_rolling.py` 完成滾動特徵（累積、近期、EWMA、先驗作特徵）
- [x] 輕量模型：Logistic/LightGBM（時序切分驗證）
- [x] 產生 `submission_B.csv`
- [x] 撰寫 `summary_B.md`

## Phase 4 — 策略 C：語義嵌入 kNN（個人 + 全域）
- [x] 在 `src/C_semantic_knn.py` 完成句向量嵌入與 kNN 加權
- [x] 與 A 的基線融合（固定權重或簡單學習權重）
- [x] 產生 `submission_C.csv`
- [x] 撰寫 `summary_C.md`

## Phase 4B — 策略 D：Boosting Stacking
- [x] 在 `src/D_stacking.py` 實作 LightGBM/CatBoost/XGBoost stacking
- [x] 產生 `submission_D_stacking.csv` 並觀察 Kaggle 分數
- [x] 撰寫 `summary_D.md`

## Phase 4C — 策略 E：Question-level CV + Rich Features
- [x] 在 `src/E_stacking.py` 加入 question-level CV 與文本/概念互動特徵
- [x] 產生 `submission_E_stacking.csv` 上傳 Kaggle 觀察結果
- [x] 撰寫 `summary_E.md`

## Phase 5 — 驗證與集成
- [x] 設計以學生為群組、內含時序切分的驗證流程（AUROC）
- [x] 將 A/B/C 的 OOF/驗證輸出做權重融合或 meta-LR
- [x] 對比單一與集成的 AUROC

## Phase 6 — 交付物與報告
- [x] 產生最終 `submission.csv` 並上傳 Kaggle
- [ ] 撰寫報告（四題）：特徵工程、文本與標籤整合、架構對比、錯誤分析
- [x] 打包程式與 README（執行方式、環境需求、重現步驟）

---

進度概況（滾動更新）：
- [x] 規劃文件 `plan.md`
- [x] A：程式與說明文件
- [x] B：程式與說明文件
- [x] C：程式與說明文件
- [x] 集成與驗證
- [ ] 最終提交與報告


