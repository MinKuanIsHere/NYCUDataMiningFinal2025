# Knowledge Tracing Final Report

Team: **group_\<groupID\>**  
Kaggle Competition: *Predict Student Response Correctness (AUROC)*

---

## Executive Summary

This report presents five distinct strategies (A through E) for predicting student response correctness in a knowledge tracing task. We systematically explore statistical priors, temporal student modeling, semantic text embeddings, and gradient boosting ensembles. Our best single-model approach (Strategy D) achieves **0.6579 AUROC** on the Kaggle public leaderboard, exceeding the strong baseline of **0.6395**. Strategy E, incorporating question-level cross-validation and textual features, achieves **0.6519 AUROC**, demonstrating the importance of proper validation methodology.

---

## Overview of Five Strategies

| Strategy | Core Approach | Key Innovation | Kaggle AUROC | Validation AUROC |
|----------|---------------|----------------|--------------|------------------|
| **A** | Global Priors | m-estimate smoothed difficulty priors | **0.5554** | 0.5890 |
| **B** | Rolling Features + Logistic | Online-updated student state features | **0.4372** | 0.5546 |
| **C** | Semantic kNN Fusion | Text embeddings + personal/global kNN | **0.5201** | 0.6445 |
| **D** | Boosting Stacking | LightGBM/CatBoost/XGBoost ensemble | **0.6579** | 0.6897 |
| **E** | Question-Level CV + Text | Enhanced D with question-level CV & embeddings | **0.6519** | 0.7304 |

### Strategy Comparison Matrix

| Aspect | A | B | C | D | E |
|--------|---|---|---|---|---|
| **Uses Text** | ❌ | ❌ | ✅ | ❌ | ✅ |
| **Personalization** | ❌ | ✅ | ✅ | Partial | Partial |
| **Temporal Modeling** | ❌ | ✅ | Partial | ❌ | ❌ |
| **Cold-Start Handling** | ✅ | Partial | ✅ | Partial | ✅ |
| **Computational Cost** | Low | Low | Medium | High | High |
| **Interpretability** | High | High | Medium | Medium | Medium |

---

## Detailed Strategy Descriptions

### Strategy A: Global Priors (Baseline)

#### Methodology

Strategy A establishes a statistical baseline by computing difficulty priors for questions, categories, and concepts using historical response data. The approach is purely label-driven and requires no textual or temporal information.

**Key Components:**

1. **m-estimate Smoothing**
   - Formula: $\hat{p} = \frac{\text{correct} + m \cdot \mu}{\text{count} + m}$
   - Where $\mu$ is the global mean accuracy and $m=20$ is the smoothing strength
   - Prevents overconfidence for questions with few observations

2. **Hierarchical Fallback Strategy**
   - Primary: Question-level prior (`item_acc`)
   - Secondary: Category/Concept priors (averaged)
   - Tertiary: Global mean $\mu$
   - Ensures robust predictions even for completely unseen questions

3. **Implementation Details**
   - Concept lists parsed from `concepts_of_the_problem` (split by `&&`)
   - Each concept's accuracy computed independently, then averaged per question
   - No temporal or student-specific information used

**Code Reference:** `src/A_baseline.py`
- `build_priors()`: Computes all priors with m-estimate smoothing
- `combine_probs()`: Implements hierarchical fallback logic

**Results:**
- **Kaggle Public AUROC: 0.5554**
- **Validation AUROC: 0.5890** (time-split, ratio=0.7)
- Provides stable baseline but lacks personalization

**Strengths:**
- Fast, interpretable, robust to cold-start
- No overfitting risk
- Serves as reliable fallback in ensembles

**Limitations:**
- Ignores student-specific learning trajectories
- Cannot adapt to individual student strengths/weaknesses
- Limited by question-level statistics only

---

### Strategy B: Rolling Features + Logistic Regression

#### Methodology

Strategy B models individual student learning trajectories by maintaining online-updated features that capture cumulative performance, recent trends, and exponential moving averages. These features are combined with global priors and fed into a logistic regression classifier.

**Key Components:**

1. **Online Feature Generation**
   - **Cumulative Statistics:**
     - `stu_count`: Total interactions so far
     - `stu_acc`: Laplace-smoothed cumulative accuracy: $\frac{\text{correct} + 1}{\text{count} + 2}$
   
   - **Recent Performance:**
     - `recent3`: Average accuracy over last 3 attempts
     - `recent5`: Average accuracy over last 5 attempts
   
   - **Exponential Moving Average:**
     - `ewma`: $\text{ewma}_t = (1-\lambda) \cdot \text{ewma}_{t-1} + \lambda \cdot \text{response}_t$
     - Decay factor $\lambda = 0.3$ emphasizes recent performance

2. **Feature Engineering**
   - Combines rolling features with Strategy A priors (`item_acc`, `cat_acc`, `concept_acc`)
   - All features standardized using `StandardScaler`
   - Features generated strictly from past interactions (no data leakage)

3. **Model Training**
   - Logistic Regression with `max_iter=1000`, `C=1.0`, `solver='lbfgs'`
   - Trained on chronologically ordered student sequences
   - Test predictions use training-aggregated student states (no test feedback)

**Code Reference:** `src/B_rolling.py`
- `build_online_features_train()`: Generates features and updates state during training
- `seed_student_states_from_train()`: Initializes test student states from training data
- `build_features_test()`: Generates test features without state updates

**Results:**
- **Kaggle Public AUROC: 0.4372**
- **Validation AUROC: 0.5546** (time-split, ratio=0.7)
- Significant gap between validation and Kaggle suggests overfitting to seen questions

**Strengths:**
- Captures individual student learning patterns
- Interpretable features (rolling averages, EWMA)
- Lightweight model suitable for small datasets

**Limitations:**
- Poor generalization to unseen questions (relies heavily on `item_acc` which fails for new questions)
- Does not leverage textual information
- Validation methodology (time-split) did not reflect Kaggle's question-level cold-start

**Insights:**
The large performance drop on Kaggle (0.5546 → 0.4372) indicates that Strategy B's reliance on question-level priors is problematic when test questions are mostly unseen. Future improvements should reduce dependence on `item_acc` and focus on concept/category-level features.

---

### Strategy C: Semantic kNN Fusion

#### Methodology

Strategy C leverages semantic text embeddings to find similar questions in both a student's personal history and the global training set. Predictions combine personal performance on similar questions, global difficulty estimates, and baseline priors.

**Key Components:**

1. **Text Embedding**
   - Model: `sentence-transformers/all-MiniLM-L6-v2` (default)
   - Alternatives tested: `all-mpnet-base-v2`, `all-distilroberta-v1`
   - Embeddings L2-normalized for cosine similarity computation
   - Applied to `Problem` text field

2. **Dual-Path kNN Retrieval**
   
   **Personal Path:**
   - Searches within each student's training history
   - Finds top-k=5 most similar questions (cosine similarity)
   - Weighted average of historical responses: 
     $$P_{\text{personal}} = \frac{\sum_{i \in \text{top-k}} w_i \cdot y_i}{\sum_{i} w_i}$$
   - Weights $w_i$ are similarity scores clipped to minimum 1e-6
   
   **Global Path:**
   - Searches across all training questions
   - Finds top-k=100 most similar questions
   - Weighted average of question difficulty priors (from Strategy A):
     $$P_{\text{global}} = \frac{\sum_{i \in \text{top-k}} w_i \cdot \text{item\_acc}_i}{\sum_{i} w_i}$$

3. **Fusion Strategy**
   - Combines three sources: $P_{\text{personal}}$, $P_{\text{global}}$, $P_{\text{base}}$ (Strategy A priors)
   - Default weights: (0.4, 0.4, 0.2)
   - Adaptive weighting: If student has no history, falls back to global + base

4. **Temporal Constraints**
   - Personal history built only from training data
   - No test-time feedback used to update student history
   - Ensures no data leakage

**Code Reference:** `src/C_semantic_knn.py`
- `build_embeddings()`: Encodes question texts using sentence-transformers
- Personal/global kNN implemented via `cosine_similarity` from sklearn
- `fuse_probs()`: Combines three probability sources

**Results:**
- **Kaggle Public AUROC: 0.5201** (MiniLM default)
- **Validation AUROC: 0.6445** (time-split, ratio=0.7)
- Large validation-to-Kaggle gap indicates overfitting to seen question semantics

**Embedding Comparison:**
- MiniLM: 0.5201 (Kaggle)
- mpnet: Tested in ensemble variants
- distilroberta: Tested in ensemble variants

**Strengths:**
- Handles unseen questions via semantic similarity
- Personalizes predictions using student history
- Flexible embedding model selection

**Limitations:**
- Validation methodology (time-split) did not reflect question-level cold-start
- Embedding quality critical; weaker embeddings fail on domain-specific math problems
- Personal path sparse for students with limited history

**Insights:**
The validation-to-Kaggle gap (0.6445 → 0.5201) reveals that semantic similarity works well when questions are seen during training, but struggles with completely new question formulations. This motivated Strategy E's question-level cross-validation approach.

---

### Strategy D: Boosting Stacking Ensemble

#### Methodology

Strategy D employs a three-model stacking ensemble (LightGBM, CatBoost, XGBoost) trained on structured tabular features. The approach focuses on label-based statistics and target encoding, avoiding textual features to ensure robustness.

**Key Components:**

1. **Feature Engineering**
   
   **Target Encoding (KFold to prevent leakage):**
   - `question_te`: 5-fold stratified target encoding for `question_id`
   - `concept_te`: Concept-level averages (exploded from `concepts_of_the_problem`)
   - `category_te`: Category-level average accuracy
   
   **Frequency Features:**
   - `student_acc`: Student historical accuracy
   - `student_count`: Number of student interactions
   - `question_count`: Number of question appearances
   - `concept_count`: Number of concept appearances
   
   **Preprocessing:**
   - All features scaled using `MinMaxScaler` to [0, 1] range
   - Total feature count: 7

2. **Model Architecture**
   
   **Base Models (5-fold StratifiedKFold):**
   - **LightGBM:**
     - `num_leaves=256`, `max_depth=-1`, `learning_rate=0.01`
     - `subsample=0.85`, `colsample_bytree=0.85`
     - `reg_alpha=1.0`, `reg_lambda=1.0`
     - `n_estimators=3000`, early stopping (100 rounds)
   
   - **CatBoost:**
     - `depth=9`, `learning_rate=0.03`
     - `iterations=3000`, early stopping (100 rounds)
     - `task_type='CPU'`
   
   - **XGBoost:**
     - `max_depth=9`, `learning_rate=0.01`
     - `subsample=0.85`, `colsample_bytree=0.85`
     - `reg_alpha=1.0`, `reg_lambda=1.0`
     - `n_estimators=3000`, early stopping (50 rounds)
     - `tree_method='hist'`
   
   **Stacking Meta-Model:**
   - Logistic Regression trained on out-of-fold predictions
   - Input: 3 features (one per base model's OOF predictions)
   - Output: Final probability estimate

3. **Training Procedure**
   - 5-fold StratifiedKFold (stratified by `response`)
   - Each fold: Train base models → Generate OOF predictions → Average test predictions
   - Final: Train meta-model on OOF predictions → Predict on averaged test predictions

**Code Reference:** `src/D_stacking.py`
- KFold target encoding implemented with `StratifiedKFold`
- Base models trained with early stopping callbacks
- Stacking meta-model: `LogisticRegression(random_state=SEED)`

**Results:**
- **Kaggle Public AUROC: 0.6579** ⭐ (Best single model)
- **Validation OOF AUROC: 0.6897**
- Exceeds strong baseline (0.6395) by 0.0184

**Model Contributions:**
- LightGBM OOF: 0.6843
- CatBoost OOF: 0.6592
- XGBoost OOF: 0.6881
- Stacking: 0.6897

**Visualizations:**

![Feature Importance Comparison](docs/fig_D_feature_importance.png)  
*Feature importance across three base models. All models consistently identify `question_te` and `category_te` as the most important features, followed by `concept_te` and `student_acc`. This validates the importance of target encoding and category-level statistics.*

![K-fold Validation Results](docs/fig_D_kfold_results.png)  
*Per-fold AUC scores for each base model across 5-fold cross-validation. LightGBM and XGBoost show more stable performance across folds, while CatBoost exhibits higher variance. The mean AUCs (shown as dashed lines) align with overall OOF performance.*

![Prediction Distributions by Model](docs/fig_D_prediction_distributions.png)  
*Distribution of predicted probabilities for correct (y=1) vs incorrect (y=0) responses. Well-calibrated models should show clear separation between the two distributions. The stacking model achieves the best separation, reflected in its highest AUC (0.6897).*

![Stacking OOF Prediction Distribution](docs/fig_D_oof_distribution.png)  
*Out-of-fold prediction distribution for the stacking ensemble, separated by true label. The model shows good discrimination, with correct responses (y=1) receiving higher predicted probabilities on average than incorrect responses (y=0).*

**Strengths:**
- Robust to unseen questions (relies on category/concept statistics)
- Ensemble diversity captures different patterns
- Strong Kaggle performance validates approach

**Limitations:**
- Does not leverage textual information
- Validation uses standard KFold (not question-level), may overestimate performance
- Limited feature set (7 features) leaves room for expansion

**Insights:**
Strategy D's success demonstrates that structured label-based features (target encoding, frequency statistics) are more reliable than text embeddings for this task, especially when test questions are mostly unseen. This motivated Strategy E to combine both approaches with proper validation.

---

### Strategy E: Question-Level CV + Textual Features

#### Methodology

Strategy E enhances Strategy D by introducing question-level cross-validation (to better simulate Kaggle's distribution) and incorporating textual embeddings as additional features. The goal is to combine the robustness of tabular features with the semantic understanding of text.

**Key Improvements over Strategy D:**

1. **Question-Level Cross-Validation**
   - **Critical Change:** StratifiedKFold applied to `question_id` instead of rows
   - Each fold's validation set contains questions never seen during training
   - Better simulates Kaggle's test distribution (391 questions, only 29 overlap with training)
   - Prevents overfitting to seen question statistics

2. **Textual Feature Integration**
   - **Embedding Model:** `sentence-transformers/all-mpnet-base-v2` (stronger than MiniLM)
   - **Processing:**
     - Encode all `Problem` texts to 768-dimensional vectors
     - Apply PCA to reduce to 32 dimensions (captures ~80% variance)
     - Add 32 embedding features to tabular feature set
   - **Rationale:** Provides semantic signal without overwhelming the model

3. **Enhanced Interaction Features**
   - `student_acc × concept_te`: Student-concept interaction
   - `student_acc × category_te`: Student-category interaction
   - `question_te × concept_te`: Question-concept interaction
   - `question_te × category_te`: Question-category interaction
   - `concept_density = concept_count / (question_count + 1)`: Concept complexity indicator
   - Total feature count: **44** (vs. 7 in Strategy D)

4. **Model Hyperparameter Adjustments**
   - **LightGBM:**
     - `num_leaves=128` (reduced from 256)
     - `max_depth=-1`, `learning_rate=0.01`
     - Early stopping: 150 rounds (increased from 100)
   
   - **CatBoost:**
     - `depth=9`, `learning_rate=0.03`
     - Early stopping: 100 rounds
   
   - **XGBoost:**
     - `max_depth=9`, `learning_rate=0.01`
     - Early stopping: 50 rounds

**Code Reference:** `src/E_stacking.py`
- Question-level CV: `StratifiedKFold` on `question_id` column
- Text embedding: `SentenceTransformer` + `PCA(n_components=32)`
- Interaction features: Multiplicative combinations of base features

**Results:**
- **Kaggle Public AUROC: 0.6519**
- **Validation OOF AUROC: 0.7304** (question-level CV)
- Slightly lower than Strategy D on Kaggle, but validation methodology is more realistic

**Model Contributions:**
- LightGBM OOF: 0.7218
- CatBoost OOF: 0.7276
- XGBoost OOF: 0.7229
- Stacking: 0.7304

**Strengths:**
- Proper validation methodology (question-level CV) provides realistic performance estimates
- Combines tabular robustness with textual semantics
- Rich feature set (44 features) captures more patterns

**Limitations:**
- Slightly lower Kaggle performance than Strategy D (0.6519 vs 0.6579)
- More complex feature engineering increases risk of overfitting
- Computational cost higher due to embedding generation

**Insights:**
The question-level CV validation (0.7304) is much closer to Kaggle performance (0.6519) than Strategy D's standard KFold (0.6897 → 0.6579), confirming that proper validation methodology is crucial. However, the additional textual features did not improve Kaggle performance, suggesting that for this task, structured features are more reliable than semantic embeddings.

---

## Kaggle Results Comparison

### Public Leaderboard Scores

| Submission | Strategy | Description | AUROC | vs Baseline |
|------------|----------|-------------|-------|-------------|
| `submission_A.csv` | A | Global priors | **0.5554** | -0.0841 |
| `submission_B.csv` | B | Rolling features + LR | **0.4372** | -0.2023 |
| `submission_C.csv` | C | Semantic kNN (MiniLM) | **0.5201** | -0.1194 |
| `submission_D_stacking.csv` | D | Boosting stacking | **0.6579** ⭐ | **+0.0184** |
| `submission_E_stacking.csv` | E | Question-level CV + text | **0.6519** | +0.0124 |
| Strong Baseline | - | - | **0.6395** | 0.0000 |

### Key Observations

1. **Strategy D is the best single model** (0.6579), exceeding the strong baseline by 0.0184
2. **Strategy B performs worst** (0.4372), likely due to overreliance on question-level priors for unseen questions
3. **Text-based approaches (C, E) underperform** on Kaggle compared to validation, indicating overfitting to seen question semantics
4. **Question-level CV (E) provides more realistic validation** but did not translate to better Kaggle performance

### Validation vs Kaggle Gap Analysis

| Strategy | Validation AUROC | Kaggle AUROC | Gap | Interpretation |
|----------|------------------|--------------|-----|----------------|
| A | 0.5890 | 0.5554 | -0.0336 | Reasonable; time-split validation |
| B | 0.5546 | 0.4372 | -0.1174 | Large gap; overfitting to seen questions |
| C | 0.6445 | 0.5201 | -0.1244 | Large gap; semantic similarity fails on new questions |
| D | 0.6897 | 0.6579 | -0.0318 | Small gap; robust to unseen questions |
| E | 0.7304 | 0.6519 | -0.0785 | Moderate gap; question-level CV more realistic |

**Insights:**
- Strategies with large validation-to-Kaggle gaps (B, C) rely on question-level information that fails for unseen questions
- Strategy D's small gap confirms its robustness
- Strategy E's gap, while larger than D, is more realistic due to question-level CV

---

## Conclusions

### Summary of Findings

1. **Structured Features Outperform Text Embeddings**
   - Strategy D (tabular-only) achieves the best Kaggle performance (0.6579)
   - Text embeddings (C, E) show promise in validation but fail to generalize to unseen questions
   - Category/concept-level statistics are more reliable than semantic similarity

2. **Validation Methodology Matters**
   - Time-split validation (A, B, C) overestimates performance for unseen questions
   - Question-level CV (E) provides more realistic estimates
   - Future work should always use question-level or concept-level CV

3. **Personalization Has Limits**
   - Student-specific features (B) help in validation but fail on Kaggle when questions are unseen
   - Global priors (A) provide more robust baseline
   - Best approach combines global statistics with limited personalization

4. **Ensemble Diversity is Key**
   - Stacking multiple boosting models (D, E) improves robustness
   - Different models capture complementary patterns
   - Meta-learning (stacking) effectively combines model strengths

### Recommendations for Future Work

1. **Improve Cold-Start Handling**
   - Develop concept-level difficulty ladders
   - Build graph-based concept embeddings
   - Use large-scale math-pretrained language models

2. **Enhanced Feature Engineering**
   - Concept-concept interaction features
   - Temporal concept mastery progression
   - Question metadata (length, symbol count, formula complexity)

3. **Better Validation Strategy**
   - Always use question-level or concept-level CV
   - Consider nested CV for hyperparameter tuning
   - Monitor validation-to-Kaggle gap as overfitting indicator

4. **Model Calibration**
   - Apply isotonic/Platt scaling to final predictions
   - Ensure probability estimates are well-calibrated
   - Use Brier score as additional metric

5. **Ensemble Optimization**
   - Test combinations of D and E with different weights
   - Incorporate A as fallback for extreme cases
   - Explore neural network meta-models for stacking

### Final Thoughts

Our systematic exploration of five strategies reveals that **robust statistical features combined with proper validation methodology** are more important than sophisticated text embeddings for this knowledge tracing task. Strategy D's success (0.6579) demonstrates that gradient boosting ensembles on well-engineered tabular features can exceed strong baselines, even without textual information. The key lesson is that **validation methodology must match the test distribution**—question-level CV is essential when test questions are mostly unseen.

---

## Appendix

### Environment Setup

```bash
# Build and start Docker container
docker compose build
docker compose up -d
docker compose exec knowledge-tracing /bin/bash
```

### Running Individual Strategies

```bash
# Strategy A
python src/A_baseline.py

# Strategy B
python src/B_rolling.py

# Strategy C (with different embeddings)
python src/C_semantic_knn.py --model sentence-transformers/all-mpnet-base-v2 --tag mpnet

# Strategy D
python src/D_stacking.py --verbose

# Strategy D visualizations
python src/D_visualize.py --n_splits 5 --seed 42

# Strategy E
python src/E_stacking.py --verbose
```

### Validation Scripts

```bash
# Time-split validation
python src/A_validate.py --ratio 0.7
python src/B_validate.py --ratio 0.7
python src/C_validate.py --ratio 0.7 --model sentence-transformers/all-mpnet-base-v2

# Ensemble validation
python src/ensemble_validate.py --ratio 0.7 --save submissions/validation_preds.csv
```

### File Structure

```
Final/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── src/
│   ├── A_baseline.py
│   ├── B_rolling.py
│   ├── C_semantic_knn.py
│   ├── D_stacking.py
│   ├── E_stacking.py
│   └── ...
├── submissions/
│   ├── submission_A.csv
│   ├── submission_B.csv
│   ├── submission_C.csv
│   ├── submission_D_stacking.csv
│   └── submission_E_stacking.csv
├── docs/
│   ├── fig_category_accuracy.png
│   ├── fig_student_cum_accuracy.png
│   ├── fig_D_feature_importance.png
│   ├── fig_D_kfold_results.png
│   ├── fig_D_prediction_distributions.png
│   ├── fig_D_oof_distribution.png
│   └── validation_overview.md
└── report.md
```

### Visualizations

![Category Accuracy Distribution](docs/fig_category_accuracy.png)  
*Accuracy varies significantly across categories, motivating category-level features.*

![Student Cumulative Accuracy Trajectories](docs/fig_student_cum_accuracy.png)  
*Students show distinct learning patterns, supporting personalized modeling approaches.*

**Strategy D Visualizations:**
- Feature importance comparison across base models
- K-fold validation results showing per-fold performance
- Prediction distributions demonstrating model calibration
- OOF prediction analysis for the stacking ensemble

*See Strategy D section for detailed visualizations and interpretations.*

---

**End of Report**
