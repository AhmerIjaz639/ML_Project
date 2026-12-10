# Deviations and missing details

| # | Item | Paper says | What we do | Reason |
|---|---|---|---|---|
| 1 | Number of records | 5,126 | Three runs: A full 11,055, B no duplicates (5,849), C random 5,126-row subsample of B (seed 8888) | Source of 5,126 not explained; UCI has 11,055 |
| 2 | Hyperparameters | not given | scikit-learn defaults (see config.yaml) | Paper silent |
| 3 | Experiment A tool | Azure ML Studio | scikit-learn analogs for LR, RF, GB, MLP, SVM, Perceptron only | Azure algorithms differ; 3 Azure models have no analog |
| 4 | Feature selection order | before split (on all data) | Same as paper (main) + leakage-free version (train only) as a check | Possible leakage in the paper |
| 5 | Positive class | not stated clearly | phishing = positive (checked from Table III/IV arithmetic and label counts) | Needed for precision/recall |
| 6 | Voting rule | "majority of models" | hard majority vote of 7 models (no ties possible) | Matches the text |
| 7 | Library versions | not given | recorded in requirements.txt | Paper silent |
| 8 | (add more here as you find them) | | | |
