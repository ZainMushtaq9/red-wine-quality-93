# Red Wine Quality Prediction

## 1. Title

Red Wine Quality Prediction: High-Quality Detection from 11 Physicochemical Features, Deduped Before the Split, with SVC at 0.8824

## 2. Abstract

This project predicts whether a red wine is high quality (sensory quality score ≥ 7) from 11 physicochemical measurements — acidity, sugar, sulfur dioxide, density, pH, sulphates and alcohol. The data are 1,599 red wines from the Vinho Verde region of Portugal; 240 exact-duplicate rows (15.01% of the file) are removed before the split, leaving 1,359 wines, of which 184 (13.54%) are high quality. The split is 75/25, stratified, seed 42: 1,019 train, 340 test.

SVC (RBF kernel, scaled) is the best model at test accuracy **0.8824** (300/340 correct), macro precision 0.7679, macro recall 0.6386, macro F1 0.6732 and ROC-AUC 0.8557, with 5-fold cross-validation accuracy **0.8881** (std 0.0046). The majority-class baseline scores 0.8647 — the best model beats it by less than 2 points on accuracy, because accuracy flatters any model when only 13.5% of wines are high quality. The earlier report's 0.9300 does not verify: it kept the 240 exact-duplicate rows in the data, so identical wines sat on both sides of the split and inflated the score. With dedup before the split the same task scores 0.8824, and the honest weakness is visible: high-quality recall is only 0.3043 — the model finds 14 of the 46 high-quality wines in the test set.

## 3. Gap

The earlier version of this notebook reported 0.9300, and that number was quoted as the result. It does not hold. The file contains 240 exact-duplicate rows — 15.01% of all wines — and the earlier version split the data without removing them, so identical wines landed on both sides of the train/test split. A model evaluated that way is partly recognising wines it has already seen. It is the same leakage pattern as a random split over near-duplicate rows, and it inflates accuracy by about 5 points.

What was missing was a run that removes the duplicates before the split and reports the metrics that matter for an imbalanced target — balanced accuracy, macro F1 and high-quality recall — instead of headline accuracy alone.

## 4. Innovation

The fix is a **dedup-before-split rebuild with imbalance-honest metrics**:

- **Duplicates removed before the split.** All 240 exact-duplicate rows are dropped first (1,599 → 1,359 rows), so no wine can appear on both sides of the split. The dedup is verified: 0 duplicate rows remain after cleaning.
- **Binary target with the imbalance stated.** High quality is quality ≥ 7 (184 wines, 13.54%); the majority-class baseline (0.8647) is reported next to every model, so a 0.88 accuracy is read for what it is — barely above always guessing "low quality".
- **Four models, one split.** Logistic Regression, Random Forest (300 trees), Gradient Boosting and SVC (RBF, probability estimates on) all run on the same 75/25 stratified split (seed 42).
- **Permutation importance on the test set.** Instead of impurity-based importance, the report gives permutation importance (accuracy drop when a feature is shuffled): alcohol 0.0194, sulphates 0.0118, residual sugar 0.0076, density 0.0076 — and pH at −0.0012, meaning shuffling pH slightly helps, i.e. pH carries no signal here.

## 5. Methodology

1. **Load** the local file `data_winequality-red.csv` (1,599 rows, 12 columns).
2. **Explore** the raw data: shape, columns, dtypes, missing values (0), exact-duplicate rows (240, 15.01%), descriptives, quality distribution (scores 3–8), group means by high-quality label, correlations with quality.
3. **Clean**: drop the 240 exact-duplicate rows (1,599 → 1,359 rows, 0 duplicates remain, 0 missing values). Build the binary target `high_quality` = quality ≥ 7 (184 wines, 13.54%).
4. **Split** 75/25, stratified, seed 42: train 1,019 (high-quality rate 0.1354), test 340 (high-quality rate 0.1353).
5. **Baseline**: majority class (low quality), test accuracy 0.8647, balanced accuracy 0.5.
6. **Train** four models: Logistic Regression (max_iter=1000, scaled), Random Forest (300 trees), Gradient Boosting, SVC (RBF, probability=True, scaled).
7. **Validate** with 5-fold stratified cross-validation on the training set (SVC) and a learning curve (3-fold, accuracy).
8. **Evaluate** on the 340 held-out test wines: accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC, classification report, confusion matrix, ROC curves, permutation importance on the test set, per-class results. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 1,599 red wines from the Vinho Verde region of Portugal, with physicochemical tests and a sensory quality score (Cortez et al. 2009), in the local file `data_winequality-red.csv`. **The data file is not shipped in the repository** — place `data_winequality-red.csv` in the same folder as the notebook to rerun it.

| Item | Value |
|---|---|
| File | `data_winequality-red.csv` (not shipped in the repository) |
| Rows as shipped | 1,599 |
| Columns | 12 — 11 features + `quality` |
| Features | fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol |
| Target | Binary `high_quality` = quality ≥ 7 |
| Exact-duplicate rows | 240 (15.01%) — removed before the split |
| Rows after cleaning | 1,359 (0 duplicates, 0 missing values) |
| High-quality wines | 184 (13.54%); low quality 1,175 (86.46%) |
| Quality scores | 3–8; mean alcohol by quality rises from 9.89 (score 5) to 12.16 (score 8) |
| Strongest signals | alcohol r = 0.4803 with quality; volatile acidity r = −0.3952; sulphates r = 0.2488 |
| Train / test split | 75/25, stratified, seed 42 → train 1,019, test 340 |

High-quality wines average more alcohol (11.553 vs 10.257), less volatile acidity (0.406 vs 0.549), more sulphates (0.746 vs 0.645) and much less total sulfur dioxide (35.359 vs 48.622) than low-quality wines. Alcohol by quality score rises monotonically from 9.89 at score 5 to 12.16 at score 8.

![Feature distributions](figures/feature-distributions.png)

![Alcohol by high-quality label](figures/alcohol-by-quality.png)

![Correlation matrix](figures/correlation-matrix.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 340)

| Model | Test accuracy | Balanced accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold, train only) |
|---|---|---|---|---|---|---|---|
| **SVC** | **0.8824** | 0.6386 | 0.7679 | 0.6386 | 0.6732 | 0.8557 | **0.8881** |
| RandomForest | 0.8765 | 0.6443 | 0.7391 | 0.6443 | 0.6738 | 0.8747 | — |
| LogisticRegression | 0.8706 | 0.6318 | 0.7183 | 0.6318 | 0.6583 | 0.8742 | — |
| GradientBoosting | 0.8618 | 0.6542 | 0.6953 | 0.6542 | 0.6706 | 0.8751 | — |

Best model by test accuracy: **SVC**. The majority-class baseline scores **0.8647** accuracy with balanced accuracy 0.5 — every model beats it on accuracy by under 2 points, which is why balanced accuracy and macro F1 are the numbers to read: the best balanced accuracy is Gradient Boosting at 0.6542, and the best macro F1 is Random Forest at 0.6738. The four models are within 0.02 of each other on every metric — the differences between them are noise, not signal.

### Cross-validation folds (SVC, 5-fold, accuracy)

| CV accuracy per fold | CV mean | CV std |
|---|---|---|
| 0.8873, 0.8873, 0.8873, 0.8824, 0.8966 | 0.8881 | 0.0046 |

### Classification report — SVC, test set (n = 340)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| low quality | 0.8994 | 0.9728 | 0.9346 | 294 |
| high quality | 0.6364 | 0.3043 | 0.4118 | 46 |
| **Accuracy** | | | **0.8824** | **340** |
| Macro avg | 0.7679 | 0.6386 | 0.6732 | 340 |
| Weighted avg | 0.8638 | 0.8824 | 0.8639 | 340 |

Confusion matrix (rows true, columns predicted): [[286, 8], [32, 14]] — the model finds only **14 of 46** high-quality wines; 32 are called low quality. Low-quality recall is 0.9728, so the model is a good low-quality detector and a poor high-quality one.

![ROC curves](figures/roc-curves.png)

### Permutation importance (SVC, test set)

| Feature | Importance (accuracy drop) |
|---|---|
| alcohol | 0.0194 |
| sulphates | 0.0118 |
| residual sugar | 0.0076 |
| density | 0.0076 |
| chlorides | 0.0053 |
| fixed acidity | 0.0047 |
| volatile acidity | 0.0047 |
| free sulfur dioxide | 0.0047 |
| citric acid | 0.0041 |
| total sulfur dioxide | 0.0012 |
| pH | −0.0012 |

All importances are small (the largest is under 0.02) — no single feature drives the model, and pH carries no signal at all (shuffling it slightly improves accuracy).

![SVC permutation importances (test set)](figures/permutation-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 1,019 training wines only. SVC scores 0.8873, 0.8873, 0.8873, 0.8824, 0.8966 (mean 0.8881, std 0.0046). Test accuracy 0.8824 sits 0.0057 below the CV mean — CV and test agree closely, so the test result is not a lucky split.
- **Train/test gap:** SVC train accuracy 0.9028, test accuracy 0.8824, gap 0.0205. The learning curve's validation accuracy climbs from 0.8646 (67 rows) to 0.8862 (679 rows) while training accuracy falls from 0.9502 to 0.9013 — the two curves converge, the signature of a stable fit.
- **Overfit / underfit verdict:** neither. Train, CV and test accuracy are all within 0.02 of each other. The binding limit is the class imbalance and the sensory target: quality is a human tasting score (median of at least 3 tasters), so it carries tasting noise no physicochemical model can remove, and only 46 high-quality wines sit in the test set.
- **Honest reading of 0.8824:** the score is real under the deduped protocol, and its limits are the protocol's limits. It is measured on 1,599 wines from one region (Vinho Verde, Portugal), one grape set, one set of vintages; a different 75/25 split moves the numbers; and accuracy flatters the model — high-quality recall 0.3043 is the number that matters for finding good wines, and it is weak. This notebook must not be used to grade wine or to make buying or pricing decisions.
- **Data quality:** 0 missing values; 240 exact-duplicate rows removed before the split, 0 remain after cleaning.

![Learning curve (SVC)](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (SVC, test accuracy 0.8824) live on 3 randomly sampled held-out test wines (seed 42), with the true label next to each prediction:

| Sample | Alcohol (% vol) | Predicted | True | Verdict |
|---|---|---|---|---|
| 1 | 9.3 | low quality | low quality | CORRECT |
| 2 | 10.0 | low quality | low quality | CORRECT |
| 3 | 12.9 | high quality | high quality | CORRECT |

**Correct: 3 / 3.** The third sample is one of the 14 high-quality wines the model does find — its alcohol (12.9%) is well above the high-quality mean (11.553).

## 10. Future plan

1. **Fix high-quality recall.** Only 14 of 46 high-quality test wines are found; a lower decision threshold, class weights or a cost-sensitive loss should be tested specifically on high-quality recall, with the precision cost stated.
2. **More wines, more regions.** 1,359 wines from one region is thin; white wines, other regions and other vintages would test whether the alcohol/sulphates signal generalises.
3. **Ordinal target.** Quality is an ordered score (3–8), not a binary label; ordinal regression or a regressor on the score itself may use more of the information than the ≥ 7 cut.
4. **Calibration.** The 0.5 decision threshold was not tuned; a tuned threshold on the SVC probabilities should be tested on the training folds.
5. **Repeated splits.** Report the mean and spread over several 75/25 splits instead of a single split, since one split moves the numbers at n = 340.
6. **Taster noise.** Model the tasting noise explicitly (e.g. by predicting the score distribution) rather than treating the median taster score as ground truth.

## 11. References

- Red Wine Quality Dataset (Cortez et al. 2009) — 1,599 red wines from the Vinho Verde region of Portugal, physicochemical tests plus a sensory quality score; file `data_winequality-red.csv`. (Data provenance; the file is not shipped in this repository.)
- Scikit-learn — LogisticRegression, RandomForestClassifier, GradientBoostingClassifier, SVC, StandardScaler, Pipeline, StratifiedKFold cross-validation, permutation importance, learning curves, classification metrics.
- NumPy / pandas / Matplotlib — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `46-red-wine-quality-93-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data file.
- **File needed in the same folder:** `data_winequality-red.csv` (1,599 rows, 12 columns). The notebook loads this local file only — no download step and no external data path. The file is not shipped in the repository.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, scikit-learn. Random seeds are fixed (`random_state=42`) for the split, the models and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** drop 240 exact-duplicate rows first (1,599 → 1,359); binary target quality ≥ 7; 75/25 stratified split (seed 42) → train 1,019, test 340.
- **Expected outputs:** SVC test accuracy 0.8824 with CV 0.8881; Random Forest 0.8765; Logistic Regression 0.8706; Gradient Boosting 0.8618; majority baseline 0.8647; high-quality recall 0.3043 (14 of 46); final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
