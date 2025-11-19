# Report Outline

## 1. Preprocessing & Feature Engineering (10%)
- Describe general data cleaning (missing `student_process`, concept parsing).
- Explain priors: m-estimate smoothing for item/category/concept.
- Detail rolling features (counts, EWMA, recent K) and how they evolve.
- Mention sentence embeddings for C; caching HuggingFace models.
- Note experiments on smoothing strength, recent window sizes.

## 2. Text + Label Integration (10%)
- Compare A vs B vs C use of textual metadata.
- Highlight C's semantic embeddings + priors fusion.
- Discuss concept labels vs raw problem text.
- Provide validation metrics for how text features improved AUROC.

## 3. Model Architectures (10%)
- Strategy A: statistical baseline.
- Strategy B: logistic regression with rolling features (scaler, hyperparams).
- Strategy C: semantic kNN (personal/global), weighting scheme.
- Mention ensemble approach and why chosen weights.

## 4. Error Analysis (10%)
- Summarize validation errors: AUROC gaps between A/B/C.
- Identify categories/concepts with poor performance (to be filled from future analysis).
- Discuss limitations (small data, reliance on textual similarity).
- Propose future improvements (larger language models, sequence models, calibration).

## Appendix Suggestions
- Environment setup recap (Docker, requirements).
- Command list for reproduction (A/B/C scripts, validation, final submission).
- Observations on data characteristics (student counts, class balance).

