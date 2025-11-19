# Validation Overview

- Split: per student chronological split, train ratio 0.70 (Train 2,547 / Val 1,098 interactions)
- m-estimate smoothing: 20
- C-strategy k settings: personal=5, global=100

| Strategy | AUROC |
| --- | --- |
| A — Global priors | 0.5890 |
| B — Rolling features + Logistic | 0.5546 |
| C — Semantic kNN fusion | 0.6445 |
| D — Boosting stacking (OOF) | 0.6897 |
| E — Question-level CV stacking (OOF) | 0.7304 |

## Ensembles

- Best weighted average (grid step 0.1): **0.6446** with weights A/B/C = **0.0 / 0.1 / 0.9**
- Logistic stacking (features = [A, B, C]): **0.6434**
- *Future work*: 將策略 D / E 納入集成需重新蒐集 OOF 預測

Validation predictions saved to `submissions/validation_preds.csv`.

