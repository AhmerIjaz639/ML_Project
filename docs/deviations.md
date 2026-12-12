# Deviations and missing details

| # | Item | Paper says | What we do | Reason |
|---|---|---|---|---|
| 1 | Number of records | 5,126 | Three runs: A full 11,055, B no duplicates (5,849), C random 5,126-row subsample of B (seed 8888) | Source of 5,126 not explained; UCI has 11,055 |
| 2 | Hyperparameters | not given | scikit-learn defaults, except Logistic Regression and MLP use `max_iter: 1000` as configured; stochastic estimators use the run seed | Paper silent; iteration limits are raised to allow convergence |
| 3 | Experiment A tool | Azure ML Studio | The seven configured scikit-learn classifiers are run individually on all 30 features for Run A | Azure algorithms and defaults differ; these are analogs, not identical implementations |
| 4 | Feature selection | Random-forest-regressor importance, retain nine features | Use the nine feature names explicitly listed in the paper; record regressor importances as a diagnostic | Source rows and selection details are not fully specified, so ranking the provided data may not reproduce the paper's exact subset |
| 5 | Positive class | not stated clearly | phishing = positive (checked from Table III/IV arithmetic and label counts) | Needed for precision/recall |
| 6 | Voting rule | "majority of models" | hard majority vote of 7 models (no ties possible) | Matches the text |
| 7 | Library versions | not given | Installed versions are used; requirements.txt lists the required packages but does not pin versions | Paper silent |
| 8 | (add more here as you find them) | | | |
