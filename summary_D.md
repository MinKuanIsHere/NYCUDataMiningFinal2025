## Strategy D — Boosting Stacking Ensemble

目的：利用梯度提升模型（LightGBM、CatBoost、XGBoost）的多樣化特徵學習能力，在結構化特徵上進行 stack ensemble，以補強先前策略在新題上缺乏結構訊息建模的弱點。

關鍵作法：
- 特徵工程：
  - `question_te`：對 `question_id` 做 5-fold target encoding（避免洩漏）
  - `concept_te`：將 `concepts_of_the_problem` 拆解為概念清單，對每個概念計算訓練平均正確率後取平均
  - `category_te`：`category` 的平均正確率
  - `student_acc`：學生歷史正確率
  - `student_count`、`question_count`、`concept_count`：頻率特徵
  - 以上特徵以 MinMaxScaler 縮放
- 模型訓練：
  - 使用 `StratifiedKFold`（預設 5 折），在每折上訓練 LightGBM、CatBoost、XGBoost
  - 蒐集 out-of-fold 預測並對測試集取平均
  - 以 LogisticRegression 對三個模型的 OOF 預測做 stacking，產出最終分數

程式：`src/D_stacking.py`
- 依賴：`lightgbm`、`xgboost`、`catboost`
- `python src/D_stacking.py --verbose` 會輸出每折 AUC 與最後 Stacking OOF AUC
- 預設輸出 `submissions/submission_D_stacking.csv`

驗證：
- 目前 5-fold stacking OOF AUROC ≈ 0.6897
- 待與 Kaggle 公開分數比較，評估是否需要增減特徵或調參

下一步建議：
- 將 `submission_D_stacking.csv` 上傳 Kaggle，確認泛化表現
- 將 D 納入 ensemble（可使用 `make_final_submission.py --weights ... --c_file ...` 延伸至四模型集成）
- 進一步擴充特徵（如 category/concept 組合、題目文本向量）、調整 boosting 參數或折數

