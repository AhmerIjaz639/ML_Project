# Deviations and missing details

| # | Item | Paper says | What we do | Reason |
|---|---|---|---|---|
| 1 | Number of records | 5,126 | Three runs: A full 11,055, B no duplicates (5,849), C random 5,126-row subsample of B (seed 8888) | Source of 5,126 not explained; UCI has 11,055 |
| 2 | Hyperparameters | not given | scikit-learn defaults, except Logistic Regression and MLP use `max_iter: 1000` as configured; stochastic estimators use the run seed | Paper silent; iteration limits are raised to allow convergence |
| 3 | Experiment A tool | Azure ML Studio | The seven configured scikit-learn classifiers are run individually on all 30 features for Run A | Azure algorithms and defaults differ; these are analogs, not identical implementations |
| 4 | Feature selection | Random-forest-regressor importance, retain nine features | Use the nine feature names explicitly listed in the paper; record regressor importances as a diagnostic | Source rows and selection details are not fully specified, so ranking the provided data may not reproduce the paper's exact subset |
| 5 | Positive class and Table III/IV arithmetic | Table III labels 560/18/29/419 as TP/FN/FP/TN; Table IV reports precision 0.935, recall 0.959, F1 0.947, without clearly defining the positive class | Our code maps UCI phishing (-1) to positive (1). Literal Table III counts as phishing-positive give precision 0.951, recall 0.969, F1 0.960. Properly swapping positive class gives precision 0.959, recall 0.935, F1 0.947. Neither orientation reproduces Table IV's precision and recall in that order. | Table III headers/counts and Table IV metrics are internally inconsistent; we retain the explicit UCI label mapping and disclose that direct precision/recall comparison is ambiguous. Accuracy remains 0.954 either way. |
| 6 | Voting rule | "majority of models" | hard majority vote of 7 models (no ties possible) | Matches the text |
| 7 | Library versions | not given | Direct project dependencies are pinned in requirements.txt for this reproduction environment | Paper silent |
| 8 | URL feature extraction | The paper describes scraping the nine features from a submitted URL | This implementation classifies pre-extracted feature rows; no URL scraper or live prediction service is included | The provided ARFF data contains the model-ready feature columns; URL scraping is outside this implementation |
| 9 | Train/test stratification | Not clearly specified | The main 80/20 split uses `train_test_split` without `stratify` | Avoid adding an unreported split behavior; class proportions in test may vary |
