# Knowledge Tracing Final Project

**Data Mining 2025 - Final Project**  
*Predicting Student Response Correctness in Knowledge Tracing*

---

## 📋 Project Overview

This project implements five distinct strategies (A through E) for predicting student response correctness in a knowledge tracing task. We systematically explore statistical priors, temporal student modeling, semantic text embeddings, and gradient boosting ensembles to achieve robust predictions on unseen questions.

### Key Results

| Strategy | Description | Kaggle AUROC | Validation AUROC |
|----------|-------------|--------------|------------------|
| **A** | Global Priors | 0.5554 | 0.5890 |
| **B** | Rolling Features + Logistic | 0.4372 | 0.5546 |
| **C** | Semantic kNN Fusion | 0.5201 | 0.6445 |
| **D** | Boosting Stacking | **0.6579** ⭐ | 0.6897 |
| **E** | Question-Level CV + Text | 0.6519 | 0.7304 |

**Best Performance:** Strategy D achieves **0.6579 AUROC**, exceeding the strong baseline (0.6395) by **0.0184**.

---

## 🎯 Strategy Summary

### Strategy A: Global Priors (Baseline)
- **Approach:** Statistical difficulty priors using m-estimate smoothing
- **Features:** Question-level, category-level, and concept-level accuracy priors
- **Strengths:** Fast, interpretable, robust to cold-start
- **Use Case:** Stable baseline for ensemble fallback

### Strategy B: Rolling Features + Logistic Regression
- **Approach:** Online-updated student learning state features
- **Features:** Cumulative accuracy, EWMA, recent performance windows
- **Strengths:** Captures individual student learning trajectories
- **Limitations:** Overfits to seen questions (large validation-to-Kaggle gap)

### Strategy C: Semantic kNN Fusion
- **Approach:** Text embeddings + personal/global kNN retrieval
- **Features:** Sentence-transformers embeddings, cosine similarity search
- **Strengths:** Handles unseen questions via semantic similarity
- **Limitations:** Validation overestimates performance on new question formulations

### Strategy D: Boosting Stacking Ensemble ⭐
- **Approach:** Three-model stacking (LightGBM, CatBoost, XGBoost)
- **Features:** Target encoding, frequency statistics, structured tabular features
- **Strengths:** Best Kaggle performance, robust to unseen questions
- **Key Insight:** Structured features outperform text embeddings for this task

### Strategy E: Question-Level CV + Textual Features
- **Approach:** Enhanced D with question-level cross-validation and text embeddings
- **Features:** 44 features including PCA-reduced embeddings and interaction terms
- **Strengths:** More realistic validation methodology
- **Insights:** Question-level CV provides better performance estimates

---

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose installed
- NVIDIA GPU (optional, for faster training)
- ~10GB disk space for Docker image and dependencies

### Environment Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Final
   ```

2. **Build Docker image:**
   ```bash
   docker compose build
   ```
   This will install all dependencies including:
   - PyTorch 2.5.1 with CUDA 12.1
   - pandas, numpy, scikit-learn
   - sentence-transformers, transformers
   - lightgbm, xgboost, catboost
   - matplotlib, seaborn

3. **Start container:**
   ```bash
   docker compose up -d
   docker compose exec knowledge-tracing /bin/bash
   ```

4. **Verify installation:**
   ```bash
   python src/eda_check.py
   ```

### Data Preparation

Place your data files in the `data/` directory:
- `data/train.csv` - Training data with response labels
- `data/test.csv` - Test data (without response column)
- `data/sample_submission.csv` - Submission format reference

---

## 📖 Usage Guide

### Running Individual Strategies

#### Strategy A: Global Priors
```bash
python src/A_baseline.py
# Output: submissions/submission_A.csv
```

#### Strategy B: Rolling Features
```bash
python src/B_rolling.py
# Output: submissions/submission_B.csv
```

#### Strategy C: Semantic kNN
```bash
# Default (MiniLM)
python src/C_semantic_knn.py

# With different embeddings
python src/C_semantic_knn.py --model sentence-transformers/all-mpnet-base-v2 --tag mpnet
python src/C_semantic_knn.py --model sentence-transformers/all-distilroberta-v1 --tag distilroberta
# Output: submissions/submission_C.csv or submission_C_<tag>.csv
```

#### Strategy D: Boosting Stacking
```bash
python src/D_stacking.py --verbose
# Output: submissions/submission_D_stacking.csv
# Generates: OOF AUC scores for each model
```

#### Strategy E: Enhanced Stacking
```bash
python src/E_stacking.py --verbose
# Output: submissions/submission_E_stacking.csv
```

### Generating Ensembles

Create weighted ensemble submissions:
```bash
# Default ensemble (A=0.0, B=0.1, C=0.9)
python src/make_final_submission.py

# Custom weights with specific C variant
python src/make_final_submission.py \
    --weights 0.7 0.0 0.3 \
    --c_file submissions/submission_C_mpnet.csv \
    --suffix A07C03_mpnet \
    --skip_a_run --skip_b_run --skip_c_run
```

### Validation and Evaluation

Run time-split validation:
```bash
# Individual strategies
python src/A_validate.py --ratio 0.7
python src/B_validate.py --ratio 0.7
python src/C_validate.py --ratio 0.7 --model sentence-transformers/all-mpnet-base-v2

# Ensemble validation
python src/ensemble_validate.py --ratio 0.7 --save submissions/validation_preds.csv
```

### Generating Visualizations

Create Strategy D visualizations:
```bash
python src/D_visualize.py --n_splits 5 --seed 42
# Generates:
# - docs/fig_D_feature_importance.png
# - docs/fig_D_kfold_results.png
# - docs/fig_D_prediction_distributions.png
# - docs/fig_D_oof_distribution.png
```

---

## 📁 Project Structure

```
Final/
├── data/                          # Data files
│   ├── train.csv                  # Training data
│   ├── test.csv                   # Test data
│   └── sample_submission.csv      # Submission format
│
├── src/                           # Source code
│   ├── A_baseline.py              # Strategy A implementation
│   ├── B_rolling.py               # Strategy B implementation
│   ├── C_semantic_knn.py          # Strategy C implementation
│   ├── D_stacking.py              # Strategy D implementation
│   ├── E_stacking.py              # Strategy E implementation
│   ├── D_visualize.py             # Strategy D visualizations
│   ├── make_final_submission.py   # Ensemble generation
│   ├── A_validate.py              # Strategy A validation
│   ├── B_validate.py              # Strategy B validation
│   ├── C_validate.py              # Strategy C validation
│   ├── ensemble_validate.py       # Ensemble validation
│   ├── eda_check.py               # Quick EDA script
│   └── validation_utils.py        # Shared validation utilities
│
├── docs/                          # Documentation and figures
│   ├── fig_category_accuracy.png
│   ├── fig_student_cum_accuracy.png
│   ├── fig_D_feature_importance.png
│   ├── fig_D_kfold_results.png
│   ├── fig_D_prediction_distributions.png
│   ├── fig_D_oof_distribution.png
│   ├── validation_overview.md
│   └── report_outline.md
│
├── submissions/                   # Generated submission files (gitignored)
│   ├── submission_A.csv
│   ├── submission_B.csv
│   ├── submission_C*.csv
│   ├── submission_D_stacking.csv
│   └── submission_E_stacking.csv
│
├── summary_A.md                   # Strategy A documentation
├── summary_B.md                   # Strategy B documentation
├── summary_C.md                   # Strategy C documentation
├── summary_D.md                   # Strategy D documentation
├── summary_E.md                   # Strategy E documentation
│
├── report.md                      # Complete project report
├── plan.md                        # Project plan and progress
├── README.md                      # This file
│
├── Dockerfile                     # Docker image definition
├── docker-compose.yml             # Docker Compose configuration
├── requirements.txt               # Python dependencies
└── .gitignore                     # Git ignore rules
```

---

## 🔍 Key Findings

### 1. Structured Features Outperform Text Embeddings
- Strategy D (tabular-only) achieves the best Kaggle performance (0.6579)
- Text embeddings show promise in validation but fail to generalize to unseen questions
- Category/concept-level statistics are more reliable than semantic similarity

### 2. Validation Methodology Matters
- Time-split validation (A, B, C) overestimates performance for unseen questions
- Question-level CV (E) provides more realistic estimates
- Validation-to-Kaggle gap is a key indicator of overfitting

### 3. Ensemble Diversity is Key
- Stacking multiple boosting models improves robustness
- Different models capture complementary patterns
- Meta-learning (stacking) effectively combines model strengths

### 4. Cold-Start Handling is Critical
- Test set contains 391 questions, only 29 overlap with training
- Strategies relying on question-level priors fail on unseen questions
- Category/concept-level features provide better generalization

---

## 📊 Performance Analysis

### Validation vs Kaggle Gap

| Strategy | Validation AUROC | Kaggle AUROC | Gap | Interpretation |
|----------|------------------|--------------|-----|----------------|
| A | 0.5890 | 0.5554 | -0.0336 | Reasonable; time-split validation |
| B | 0.5546 | 0.4372 | -0.1174 | Large gap; overfitting to seen questions |
| C | 0.6445 | 0.5201 | -0.1244 | Large gap; semantic similarity fails on new questions |
| D | 0.6897 | 0.6579 | -0.0318 | Small gap; robust to unseen questions ⭐ |
| E | 0.7304 | 0.6519 | -0.0785 | Moderate gap; question-level CV more realistic |

### Model Contributions (Strategy D)

- **LightGBM OOF:** 0.6843
- **CatBoost OOF:** 0.6592
- **XGBoost OOF:** 0.6881
- **Stacking:** 0.6897

---

## 🛠️ Technical Details

### Feature Engineering Highlights

**Strategy D Features (7 total):**
- `question_te`: 5-fold target encoding for question_id
- `concept_te`: Concept-level average accuracy
- `category_te`: Category-level average accuracy
- `student_acc`: Student historical accuracy
- `student_count`, `question_count`, `concept_count`: Frequency features

**Strategy E Features (44 total):**
- All Strategy D features
- 32 PCA-reduced text embeddings (from mpnet-base-v2)
- 5 interaction features (student×concept, question×category, etc.)

### Model Hyperparameters

**Strategy D:**
- LightGBM: `num_leaves=128`, `learning_rate=0.02`, early stopping (100 rounds)
- CatBoost: `depth=8`, `learning_rate=0.02`, early stopping (100 rounds)
- XGBoost: `max_depth=7`, `learning_rate=0.02`, early stopping (100 rounds)
- Meta-model: Logistic Regression

**Strategy E:**
- Similar base models with adjusted hyperparameters
- Question-level cross-validation (5-fold on question_id)
- Text embeddings: PCA to 32 dimensions

---

## 📚 Documentation

- **Full Report:** See `report.md` for detailed methodology, results, and analysis
- **Strategy Summaries:** Individual strategy documentation in `summary_*.md` files
- **Validation Overview:** `docs/validation_overview.md` for validation results
- **Project Plan:** `plan.md` for development progress and checklist

---

## 🔧 Troubleshooting

### Common Issues

1. **Docker build fails:**
   - Ensure Docker has sufficient disk space (~10GB)
   - Check internet connection for package downloads
   - Try: `docker compose build --no-cache`

2. **GPU not detected:**
   - Check `docker-compose.yml` GPU device ID (default: device 2)
   - Verify NVIDIA Docker runtime: `nvidia-smi`
   - Models will fall back to CPU if GPU unavailable

3. **Out of memory:**
   - Reduce `n_estimators` in boosting models
   - Use smaller embedding models (MiniLM instead of mpnet)
   - Process data in batches

4. **HuggingFace download issues:**
   - Models are cached in `~/.cache/huggingface` (mounted as volume)
   - Set `HF_HOME` environment variable if needed
   - Check `hf_transfer` is installed for faster downloads

---

## 📝 Citation

If you use this code or methodology, please cite:

```bibtex
@misc{knowledge_tracing_2025,
  title={Knowledge Tracing: Predicting Student Response Correctness},
  author={Your Name},
  year={2025},
  note={Data Mining Final Project}
}
```

---

## 📄 License

This project is for educational purposes as part of the Data Mining 2025 course.

---

## 👥 Contributors

- [Your Name/Team]

---

## 🙏 Acknowledgments

- Course instructors and TAs
- Kaggle competition organizers
- Open-source libraries: PyTorch, scikit-learn, LightGBM, XGBoost, CatBoost, sentence-transformers

---

**Last Updated:** 2025

For questions or issues, please open an issue on GitHub or contact the project maintainers.
# NYCUDataMiningFinal2025
