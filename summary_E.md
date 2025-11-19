## Strategy E — Question-Level CV Stacking with Textual Features

目的：強化策略 D，使其在新題冷啟環境下仍具穩健表現。透過 question-level cross validation 模擬 Kaggle 分布，同時加入題目文本嵌入與概念互動特徵，提升泛化能力。

### 主要改進
- **Question-level CV**：使用 StratifiedKFold 將 `question_id` 分派到不同折，每折驗證時完全看不到該批題目，貼近測試集全新題情境。
- **文本特徵**：對 `Problem` 以 `sentence-transformers/all-mpnet-base-v2` 產生 embedding，經 PCA 降維為 32 維，加入 tabular 特徵中。
- **互動特徵**：
  - `student_acc × concept_te`、`student_acc × category_te`
  - `question_te × concept_te`、`question_te × category_te`
  - `concept_density = concept_count / (question_count + 1)`
- **模型調整**：重新設定 LightGBM / CatBoost / XGBoost 的深度、學習率、正則與 early stopping。

### 程式
- `src/E_stacking.py`  
  執行：
  ```bash
  python src/E_stacking.py --verbose
  ```
  產出 `submissions/submission_E_stacking.csv`

### 驗證成效
- Question-level 5-fold OOF AUROC：**0.7304**  
  - LightGBM：0.7218  
  - CatBoost：0.7276  
  - XGBoost：0.7229  
  - Stacking：0.7304
- Kaggle public leaderboard：**0.6519**（`submission_E_stacking.csv`）

### 下一步
- 將 `submission_E_stacking.csv` 上傳 Kaggle 檢視提升幅度。
- 在最終 ensemble 中考慮以 A + E 為主體，再視情況加入 C（mpnet）或 D（tabular-only）補充。
- 可進一步嘗試 question-level + concept-level 雙重 CV、更多文本特徵（TF-IDF、數字/符號統計）以持續優化。

