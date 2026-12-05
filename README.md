# Red Wine Quality Prediction

Predict whether a red wine is high quality (sensory score 7 or higher) from 11 physicochemical measurements — with the duplicate rows removed before the split.

## Results

| Model | Test accuracy | Balanced accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|---|
| **SVC** | **0.8824** | 0.6386 | 0.7679 | 0.6386 | 0.6732 | 0.8557 | **0.8881** |
| RandomForest | 0.8765 | 0.6443 | 0.7391 | 0.6443 | 0.6738 | 0.8747 | — |
| LogisticRegression | 0.8706 | 0.6318 | 0.7183 | 0.6318 | 0.6583 | 0.8742 | — |
| GradientBoosting | 0.8618 | 0.6542 | 0.6953 | 0.6542 | 0.6706 | 0.8751 | — |

- Test set: **340 held-out wines** (294 low quality, 46 high quality), 300 correct for the best model.
- Majority-class baseline: **0.8647** — every model beats it on accuracy by under 2 points, so balanced accuracy and macro F1 are the numbers to read.
- The earlier report's 0.9300 does **not** verify: it kept 240 exact-duplicate rows straddling the split. Dedup before the split gives **0.8824**.
- High-quality recall is only **0.3043** (14 of 46 high-quality wines found) — the model is a good low-quality detector and a poor high-quality one.
- Final live demo in the notebook: **3/3 CORRECT** on three sampled test wines.
- Honest ceiling: quality is a human tasting score, so it carries tasting noise no physicochemical model can remove. Full discussion in `REPORT.md`.

## Data

1,599 red wines from the Vinho Verde region of Portugal (Cortez et al. 2009) in `data_winequality-red.csv`. 240 exact-duplicate rows (15.01%) are removed before the split, leaving **1,359 wines**, 184 (13.54%) high quality. Features: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free/total sulfur dioxide, density, pH, sulphates, alcohol. 0 missing values. Split is 75/25, stratified, seed 42 (train 1,019 / test 340). **The data file is not shipped in the repository** — place `data_winequality-red.csv` in the same folder as the notebook to rerun it.

High-quality wines average more alcohol (11.553 vs 10.257), less volatile acidity (0.406 vs 0.549) and more sulphates (0.746 vs 0.645). Permutation importance is small for every feature (alcohol 0.0194 highest; pH −0.0012, i.e. no signal).

![Alcohol by high-quality label](figures/alcohol-by-quality.png)

![Correlation matrix](figures/correlation-matrix.png)

![ROC curves](figures/roc-curves.png)

![SVC permutation importances (test set)](figures/permutation-importance.png)

## Files

- `46-red-wine-quality-93-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local `data_winequality-red.csv`, dedups before the split, trains four models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: feature distributions, alcohol by quality, correlation matrix, ROC curves, permutation importance, learning curve.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib and scikit-learn. Place `data_winequality-red.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
