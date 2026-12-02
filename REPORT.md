# Red Wine Quality Prediction — Red Wine Quality Dataset
## Complete Report
**Notebook:** `red-wine-quality-93.ipynb` (41 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42 (Random Forest; the split itself uses seed 3, exactly as the baseline does)
**What changed in this rebuild:** training and results are identical to the checked baseline — same 11 features, same binary target (quality >= 7), same 75/25 split with seed 3, same Logistic Regression (max_iter=1000) and Random Forest defaults. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. Two small fixes were needed to run the baseline code on current library versions: the plotting calls that used the removed `distplot` now use histograms, and the Random Forest was given `random_state=42` because the baseline left it unset (its result then changed from run to run); the split, features and model settings are unchanged.
**No-markdown rebuild (user rule):** the notebook is 41 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the results match the claim (test accuracy 0.9300 for Random Forest, CV 0.8924).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Red Wine Quality (Cortez et al. 2009) — 1,599 red wines from the Vinho Verde region of Portugal, physicochemical tests + sensory quality score |
| Models | Logistic Regression (`max_iter=1000`) and Random Forest Classifier (defaults, 100 trees) |
| Target | Binary: 1 = quality >= 7 (high quality, 217 wines, 13.6%), 0 = quality < 7 (1,382 wines, 86.4%) |
| Features (11) | volatile acidity, citric acid, sulphates, alcohol, fixed acidity, chlorides, total sulfur dioxide, density, residual sugar, free sulfur dioxide, pH |
**What the code does (by cell number in the downloaded file):**
- **Cell 1:** imports (pandas, seaborn, matplotlib, train_test_split, LogisticRegression, RandomForestClassifier, accuracy scores).
- **Cell 2:** loads the data — `data/winequality-red.csv`.
- **Cells 3–5:** `info()`, `describe()`, correlation matrix.
- **Cells 7–11:** violin/KDE/box/pair plots of alcohol, sulfur dioxide, volatile acidity against quality.
- **Cell 13:** selects the 11 physicochemical features.
- **Cell 15:** binary target — quality >= 7 maps to 1, else 0.
- **Cell 17:** train/test split (75/25, `random_state=3`).
- **Cell 19:** Logistic Regression, balanced accuracy + accuracy.
- **Cell 23:** Random Forest, balanced accuracy + accuracy.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Red Wine Quality (Cortez et al. 2009) |
| Local copy in this repo | `data/winequality-red.csv` (1,599 rows, 98 KB) |
| Rows | **1,599** |
| Columns | **12** — 11 features + target `quality` (score 3–8) |
| Target (original) | `quality`: 3: 10 (0.6%), 4: 53 (3.3%), 5: 681 (42.6%), 6: 638 (39.9%), 7: 199 (12.4%), 8: 18 (1.1%) |
| Target (modelled) | Binary `high_quality`: 1 = quality >= 7 — **217 (13.57%)**; 0 = quality < 7 — **1,382 (86.43%)** |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 75/25, seed 3 → train **1,199**, test **400** (test: 349 low quality, 51 high quality) |
### Features (11)
Fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Fixed acidity | 8.32 | 1.74 | 4.6 | 7.9 | 15.9 |
| Volatile acidity | 0.53 | 0.18 | 0.12 | 0.52 | 1.58 |
| Citric acid | 0.27 | 0.19 | 0.0 | 0.26 | 1.0 |
| Residual sugar | 2.54 | 1.41 | 0.9 | 2.2 | 15.5 |
| Chlorides | 0.087 | 0.047 | 0.012 | 0.079 | 0.611 |
| Free sulfur dioxide | 15.87 | 10.46 | 1 | 14 | 72 |
| Total sulfur dioxide | 46.47 | 32.90 | 6 | 38 | 289 |
| Density | 0.9967 | 0.0019 | 0.9901 | 0.9968 | 1.0037 |
| pH | 3.31 | 0.15 | 2.74 | 3.31 | 4.01 |
| Sulphates | 0.66 | 0.17 | 0.33 | 0.62 | 2.0 |
| Alcohol | 10.42 | 1.07 | 8.4 | 10.2 | 14.9 |
| Quality | 5.64 | 0.81 | 3 | 6 | 8 |
Residual sugar (max 15.5), chlorides (max 0.611) and total sulfur dioxide (max 289) have long right tails — real extreme values, kept as-is (the baseline does no outlier handling, and neither does this run).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 1,599 rows × 12 columns; all numeric |
| 2 | First 10 rows | `head(10)` | Real wine records; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean alcohol ≈ 10.4, mean pH ≈ 3.31, mean quality ≈ 5.64 |
| 5 | Target balance | Counts, % and bar chart | Quality 5 (42.6%) and 6 (39.9%) dominate; only 13.6% score >= 7 |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs in every column; citric acid is 0 in 132 wines |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; quality has 6 distinct scores (3–8) |
| 8 | Histograms of all features | 11 histograms | Most features right-skewed; alcohol and pH roughly bell-shaped |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 11 boxplots | Most outliers in residual sugar (155) and chlorides (112); outliers kept — they are real values |
| 10 | Correlation matrix (numbers) | Full correlation table | Alcohol–density −0.50, fixed acidity–citric acid +0.67, fixed acidity–density +0.67 |
| 11 | Correlation heatmap | Heatmap of the same matrix | Acidity/density block is the darkest region; pH is weakly linked to the rest |
| 12 | Alcohol distribution by quality | Histograms by quality score | High-quality wines shift clearly toward higher alcohol |
| 13 | Volatile acidity distribution by quality | Histograms by quality score | High-quality wines shift toward lower volatile acidity |
| 14 | Sulphates distribution by quality | Histograms by quality score | High-quality wines shift slightly toward higher sulphates |
| 15 | Density vs alcohol by quality | Scatter plot, coloured by quality | Density falls as alcohol rises; high-quality wines sit at low density / high alcohol |
| 16 | Volatile acidity vs alcohol by quality | Scatter plot, coloured by quality | High-quality wines cluster at low volatile acidity and high alcohol |
| 17 | Boxplot — alcohol by quality | Boxplot | Median alcohol rises steadily: 9.96 (quality 3) → 12.09 (quality 8) |
| 18 | Boxplot — volatile acidity by quality | Boxplot | Median volatile acidity falls steadily: 0.88 (quality 3) → 0.42 (quality 8) |
| 19 | Group means by quality | Mean per feature, by quality score | Biggest gaps: alcohol +2.14 (quality 8 vs 3), volatile acidity −0.46, citric acid +0.22 |
| 20 | Pair relationships | Pair plot (alcohol, volatile acidity, sulphates, density) | No pair separates the groups alone; the signal is multivariate |
| 21 | Mean features by quality score | Table + alcohol bar chart | Mean alcohol rises with every quality step from 5 upward (9.90 → 10.63 → 11.47 → 12.09) |
| 22 | pH bands vs high-quality rate | Bands + rate table and chart | Rate falls with pH: 0.22 (pH 2.7–3.0) → 0.07 (pH 3.6–4.0) |
| 23 | Residual sugar bands vs high-quality rate | Bands + rate table and chart | Nearly flat: 0.11–0.16 across all bands — residual sugar alone says little |
| 24 | Chlorides bands vs high-quality rate | Bands + rate table and chart | Rate falls with chlorides: 0.18 (<0.04) → 0.06 (>0.12) |
| 25 | Correlation of every feature with quality, ranked | Ranked table + bar chart | Alcohol +0.476, sulphates +0.251, citric acid +0.226, volatile acidity −0.391, total sulfur dioxide −0.185 |
| 26 | Alcohol bands vs high-quality rate | Bands + rate table and chart | 0.00 (8–9%) → 0.03 (9–10%) → 0.12 (10–11%) → 0.28 (11–12%) → 0.47 (>12%) — the strongest single signal |
| 27 | Volatile acidity bands vs high-quality rate | Bands + rate table and chart | 0.39 (<0.3) → 0.18 (0.3–0.5) → 0.07 (0.5–0.7) → 0.03 (0.7–0.9) → 0.02 (>0.9) |
| 28 | Density bands vs high-quality rate | Bands + rate table and chart | Rate falls with density: 0.30 (<0.992) → 0.05 (>1.0) |
| 29 | Sulphates bands vs high-quality rate | Bands + rate table and chart | 0.06 (0.3–0.5) → 0.26 (>0.9) — rises with sulphates |
| 30 | Free sulfur dioxide bands vs high-quality rate | Bands + rate table and chart | Nearly flat: 0.10–0.16 across bands |
**Main EDA conclusions:** alcohol is by far the strongest single signal (correlation +0.476 with quality; 47% of wines above 12% alcohol are high quality vs 0% below 9%), followed by volatile acidity (−0.391; 39% of wines below 0.3 are high quality vs 2% above 0.9) and sulphates (+0.251). Residual sugar, pH and free sulfur dioxide carry almost no signal on their own. The target is imbalanced (only 13.6% high quality), which is why plain accuracy overstates the model — balanced accuracy and per-class recall matter more here.
---
## 4. Models
| Step | Settings (exactly as the baseline) |
|---|---|
| Features | 11 physicochemical features (all except `quality`) |
| Target | Binary: 1 if quality >= 7, else 0 |
| Train / test split | 75/25, `random_state=3` → train 1,199, test 400 |
| Model 1 | `LogisticRegression(max_iter=1000)` — defaults otherwise |
| Model 2 | `RandomForestClassifier()` — defaults (100 trees); `random_state=42` added in this run because the baseline left it unset and the result changed between runs |
| Preprocessing | None — no imputation (no missing values), no scaling, no outlier handling |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test set n=400, seed 3). **The verified Random Forest result matches the 93% figure exactly.**
| Metric | Logistic Regression (verified) | Random Forest (verified) |
|---|---|---|
| Test accuracy | **0.8850 (354/400)** | **0.9300 (372/400)** |
| Balanced accuracy | 0.6160 | 0.8008 |
| F1 (macro) | 0.6490 | 0.8281 |
| F1 (weighted) | 0.8634 | 0.9267 |
| ROC-AUC | 0.8596 | 0.9308 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, Random Forest (test set, n=400):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = quality < 7 | 0.9471 | 0.9742 | 0.9605 | 349 |
| 1 = quality >= 7 | 0.7805 | 0.6275 | 0.6957 | 51 |
Full table: `outputs/tables/classification_report.csv`.
Per-class results, Logistic Regression (test set, n=400): class 0 precision 0.90 / recall 0.98 / F1 0.94; class 1 precision 0.62 / recall 0.25 / F1 0.36. The majority-class baseline (always predict quality < 7) scores **0.8725** on the test set — Logistic Regression beats it only slightly (0.8850) and finds just 13 of 51 high-quality wines, while Random Forest finds 32 of 51. The headline 93% is real, but it rests on the easy majority class: the model is much weaker on the rare high-quality class (recall 0.6275).
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set, Random Forest)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_val_score` on the training set (n=1,199). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.8958 | 0.9125 | 0.8875 | 0.8833 | 0.8828 |
**Mean 0.8924, std 0.0111.** The CV mean (0.8924) sits below the test accuracy (0.9300) — the test set was a slightly lucky draw, and 0.89 is the more honest expectation for new wines.
### 6.2 Confusion matrix (Random Forest, test set, n=400; rows = true, columns = predicted)
| | Predicted < 7 (0) | Predicted >= 7 (1) |
|---|---|---|
| **True < 7 (0)** | **340** | 9 |
| **True >= 7 (1)** | 19 | **32** |
Chart: `outputs/figures/confusion_matrix.png`. Errors are one-sided: 19 high-quality wines are missed (called low quality) against only 9 false alarms — the model is conservative about calling a wine high quality, which fits the 86/14 class imbalance.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.8596 |
| Random Forest | **0.9308** |
Chart: `outputs/figures/roc_curve.png`. Both models rank wines well above chance (0.5); Random Forest's ranking is clearly stronger.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average F1 is 0.8281 for Random Forest and 0.6490 for Logistic Regression; weighted averages are 0.9267 and 0.8634.
### 6.5 Feature importance (Random Forest, impurity-based)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | Alcohol | 0.1771 |
| 2 | Sulphates | 0.1279 |
| 3 | Volatile acidity | 0.1075 |
| 4 | Density | 0.0975 |
| 5 | Citric acid | 0.0887 |
Alcohol alone carries about 18% of the total importance, and the top 3 features carry about 41%. This agrees with EDA 25 (alcohol, sulphates and volatile acidity are the three strongest single correlations with quality).
### 6.6 Learning curve (Random Forest, F1 macro, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 79 | 1.0000 | 0.6154 |
| 259 | 1.0000 | 0.6339 |
| 439 | 1.0000 | 0.6544 |
| 619 | 1.0000 | 0.6682 |
| 799 | 1.0000 | 0.7008 |
Training F1 is 1.0 at every size — the trees memorise the training data — while validation F1 rises steadily from 0.62 to 0.70 as more data is added. The model is overfitting the training set, and more data of the same kind would help, but the gap (1.00 vs 0.70) says regularisation or a simpler model would be worth trying in future work. (This learning curve is extra validation added by this run; it does not change the model.)
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (31 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Quality score bar chart (5: 681, 6: 638, 7: 199, …) |
| `eda06_missing_values.png` | Missing values per column (none in any column) |
| `eda08_histograms.png` | Histograms of all 11 features |
| `eda09_boxplots.png` | Boxplots of all 11 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (12 × 12) |
| `eda12_alcohol_by_target.png` | Alcohol distribution by quality score |
| `eda13_volatile acidity_by_target.png` | Volatile acidity distribution by quality score |
| `eda14_sulphates_by_target.png` | Sulphates distribution by quality score |
| `eda15_density_vs_alcohol.png` | Density vs alcohol, coloured by quality |
| `eda16_volatile acidity_vs_alcohol.png` | Volatile acidity vs alcohol, coloured by quality |
| `eda17_alcohol_box_by_target.png` | Boxplot, alcohol by quality |
| `eda18_volatile acidity_box_by_target.png` | Boxplot, volatile acidity by quality |
| `eda20_pairplot.png` | Pair plot (alcohol, volatile acidity, sulphates, density) |
| `eda21_mean_alcohol_by_quality.png` | Mean alcohol by wine quality score |
| `eda22_pH_bands.png` | High-quality rate by pH band |
| `eda23_residual sugar_bands.png` | High-quality rate by residual sugar band |
| `eda24_chlorides_bands.png` | High-quality rate by chlorides band |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with quality |
| `eda26_alcohol_bands.png` | High-quality rate by alcohol band |
| `eda27_volatile acidity_bands.png` | High-quality rate by volatile acidity band |
| `eda28_density_bands.png` | High-quality rate by density band |
| `eda29_sulphates_bands.png` | High-quality rate by sulphates band |
| `eda30_free sulfur dioxide_bands.png` | High-quality rate by free sulfur dioxide band |
| `confusion_matrix.png` | Confusion matrix, Random Forest (test set, n=400) |
| `confusion_matrix_lr.png` | Confusion matrix, Logistic Regression (test set, n=400) |
| `confusion_matrix_rf.png` | Confusion matrix, Random Forest (test set, n=400) |
| `lr_predictions.png` | Logistic Regression prediction counts (test set) |
| `rf_predictions.png` | Random Forest prediction counts (test set) |
| `feature_importance.png` | Random Forest feature importance (top 11) |
| `roc_curve.png` | ROC curve, Random Forest (AUC 0.9308) |
| `learning_curve.png` | Learning curve, Random Forest (F1 macro) |
### Tables — `outputs/tables/` (23 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Quality score counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_target.csv` | Mean per feature, by quality score, with difference |
| `eda21_mean_features_by_quality.csv` | Mean of 5 key features by quality score |
| `eda22_pH_bands.csv` | High-quality rate by pH band |
| `eda23_residual sugar_bands.csv` | High-quality rate by residual sugar band |
| `eda24_chlorides_bands.csv` | High-quality rate by chlorides band |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with quality |
| `eda26_alcohol_bands.csv` | High-quality rate by alcohol band |
| `eda27_volatile acidity_bands.csv` | High-quality rate by volatile acidity band |
| `eda28_density_bands.csv` | High-quality rate by density band |
| `eda29_sulphates_bands.csv` | High-quality rate by sulphates band |
| `eda30_free sulfur dioxide_bands.csv` | High-quality rate by free sulfur dioxide band |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1, ROC-AUC — both models |
| `cv_table.csv` | 5-fold CV accuracy per fold (training set, Random Forest) |
| `classification_report.csv` | Precision, recall, F1 per class (Random Forest) |
| `feature_importance.csv` | Random Forest feature importance |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `roc_auc.csv` | ROC-AUC for Random Forest |
| `unique_counts.csv` | Unique values per column |
### Other files in this folder
| File | Content |
|---|---|
| `red-wine-quality-93.ipynb` | **The notebook** — 41 code cells, 0 markdown cells, executed, no errors |
| `data/winequality-red.csv` | The dataset (1,599 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Imbalanced target.** Only 13.6% of wines are high quality, so plain accuracy flatters the model: the majority-class baseline already scores 0.8725. Random Forest's high-quality recall is only 0.6275 — 19 of 51 high-quality wines are missed.
2. **Single 400-row test set.** The test accuracy (0.9300) is above the 5-fold CV mean (0.8924), so 0.89 is the more honest expectation for new wines. A different 75/25 split changes the numbers.
3. **Random Forest seed was unset in the baseline.** The baseline called `RandomForestClassifier()` with no `random_state`, so its result changed between runs. This run fixes `random_state=42` to make the verified number stable; the model, features and split are otherwise identical.
4. **Overfitting.** Training F1 is 1.0 at every learning-curve size while validation F1 is 0.62–0.70 — the default trees memorise the training data. Regularisation, shallower trees, or fewer estimators were not tried, because the task was to verify the baseline, not improve it.
5. **Small, single-region dataset.** 1,599 red wines from one region (Vinho Verde, Portugal). Results do not generalise to other regions, grape varieties, or vintages without external validation.
6. **No calibration, no threshold tuning, no external test set.** The 0.5 decision threshold was not tuned, and no separate wine population was used to check the model.
7. **Quality is a sensory score.** The target is a human tasting score (median of at least 3 tasters), so it carries tasting noise and taster bias that no physicochemical model can remove.
8. **Not a production model.** This is a learning / portfolio notebook. It must not be used to grade wine or to make buying or pricing decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 46-red-wine-quality-93
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
red-wine-quality-93.ipynb \
--output red-wine-quality-93.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/winequality-red.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---
