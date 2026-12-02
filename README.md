# Red Wine Quality Prediction — Red Wine Quality Dataset
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same 11 features,
same binary target quality >= 7, same 75/25 split with seed 3, same Logistic
Regression and Random Forest). Only the variable names were renamed
consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added.
No new models were added and nothing in the training pipeline was changed.
- **Dataset:** Red Wine Quality (Cortez et al. 2009) — 1,599 rows, 11 features, target `quality` (3–8), modelled as binary high quality (quality >= 7, 217 wines)
- **Notebook:** `red-wine-quality-93.ipynb` (41 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=400, seed 3)
The Random Forest result matches the 93% figure **exactly**.
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8850 | 0.6160 | 0.6490 | 0.8596 |
| Random Forest | **0.9300** | 0.8008 | 0.8281 | 0.9308 |
Per class, Random Forest: quality < 7 (0): precision/recall/F1 0.9471/0.9742/0.9605; quality >= 7 (1): 0.7805/0.6275/0.6957. Confusion matrix (test, n=400): [[340, 9], [19, 32]].
5-fold CV (training set, Random Forest): mean **0.8924**, std 0.0111; fold scores 0.8958, 0.9125, 0.8875, 0.8833, 0.8828. Strongest features (impurity importance): alcohol 0.1771, sulphates 0.1279, volatile acidity 0.1075. Majority-class baseline: 0.8725.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Ranked correlation with target](outputs/figures/eda25_feature_target_corr.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `red-wine-quality-93.ipynb` — clean notebook: 41 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
Logistic Regression and Random Forest training, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/winequality-red.csv` — dataset (1,599 rows)
- `outputs/figures/` — 31 PNG charts
- `outputs/tables/` — 23 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 46-red-wine-quality-93
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
red-wine-quality-93.ipynb \
--output red-wine-quality-93.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
