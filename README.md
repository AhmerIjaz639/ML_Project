# ML_Project_Group
## Reproduction of "Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning"

**Course:** Machine Learning | **Semester:** 5 | 
---

## 1. What this project does
We reproduce the experiments of the paper below: feature selection (random forest, 9 features) followed by a 7-model majority-vote ensemble on the UCI Phishing Websites dataset, using the paper's seed (8888) and 80:20 split. We also reproduce the paper's "Experiment A" idea (individual models on all 30 features) using scikit-learn analogs.

Our result is an **approximate reproduction**: the paper reports 5,126 records but the UCI dataset has 11,055, and hyperparameters are not given. Every deviation is listed in `docs/deviations.md`.

## 2. Paper
- **Title:** Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning
- **Authors:** A. A. Ubing, S. K. B. Jasmi, A. Abdullah, NZ Jhanjhi, M. Supramaniam
- **Journal:** International Journal of Advanced Computer Science and Applications (IJACSA), Vol. 10, No. 1, 2019, pp. 252-257
- **DOI:** https://doi.org/10.14569/IJACSA.2019.0100133
- **Full text (open access):** https://thesai.org/Downloads/Volume10No1/Paper_33_Phishing_Website_Detection.pdf
- **Quartile evidence:** `paper/quartile_evidence.png` , URL --> https://www.scimagojr.com/journalsearch.php?q=21100867241&tip=sid&clean=0#google_vignette

## 3. Dataset
- **UCI Phishing Websites (dataset 327):** https://archive.ics.uci.edu/dataset/327/phishing+websites
- DOI: https://doi.org/10.24432/C51W2X
- Download steps: `data/README.md`. The data file is not re-distributed.

## 4. Folder structure
```
ML_Project_GroupXX/
├── README.md  requirements.txt  config.yaml
├── data/        dataset + download instructions
├── notebooks/   main runnable notebook
├── src/         project code (modules)
├── outputs/     logs, figures, result files
├── paper/       paper PDF, quartile evidence, reported results, feasibility text
├── report/      technical report
└── docs/        paper facts, deviations, code explanation, viva notes, AI disclosure
```

## 5. Setup
```bash
python -m venv venv
# Windows:        venv\Scripts\activate
# macOS / Linux:  source venv/bin/activate
pip install -r requirements.txt
```

## 6. How to run
1. Put `Training Dataset.arff` in `data/` (see `data/README.md`).
2. Run everything from the repository root: `python -m src.run_all`.
3. Results appear in `outputs/` (logs, figures, CSV files).

## 7. Method summary
| Step | Detail |
|---|---|
| Data | UCI Phishing Websites, 30 features, target `Result` (phishing = positive class) |
| Runs | A: full data (11,055) / B: duplicates removed (5,849) / C: 5,126-row subsample (paper size) |
| Feature selection | The paper's exact nine named features; random-forest-regressor importances are also recorded |
| Split | 80% train / 20% test, seed 8888 (paper) |
| Models | Gaussian NB, SVM, KNN, Logistic Regression, MLP, Gradient Boosting, Random Forest |
| Ensemble | Majority vote of the 7 models |
| Metrics | Accuracy, precision, recall, F1, confusion matrix |
| Repeats | Seeds 0-9: mean +/- standard deviation; 5-fold stratified CV as an extra check |

## 8. Results
Filled only from generated files. No value is assumed.

| Metric | Paper result | Our result (Run C, seed 8888) | Our result (mean +/- std) | Difference | Notes |
|---|---|---|---|---|---|
| Ensemble accuracy | 0.954 | TBD | TBD | TBD | |
| Ensemble precision | 0.935 | TBD | TBD | TBD | |
| Ensemble recall | 0.959 | TBD | TBD | TBD | |
| Ensemble F1 | 0.947 | TBD | TBD | TBD | |

## 9. Outputs and limitations
Generated CSV files and figures are written under `outputs/`. Exact numeric
agreement cannot be guaranteed: the paper does not identify how its 5,126 rows
were selected or publish model hyperparameters, and its Azure ML models differ
from scikit-learn implementations. The reproduction uses the documented
5,126-row deterministic sample and records the differences from the reported
metrics in `outputs/results/paper_comparison.csv`. See `docs/deviations.md`.

## 10. Academic integrity
Paper, dataset and libraries are cited. AI-assistant use is disclosed in `docs/AI_DISCLOSURE.md`. No metric is invented or copied without running the code.

## 11. References
1. Ubing, A. A., Jasmi, S. K. B., Abdullah, A., Jhanjhi, N., and Supramaniam, M. (2019). Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning. *IJACSA*, 10(1). https://doi.org/10.14569/IJACSA.2019.0100133
2. Dua, D., and Graff, C. (2019). UCI Machine Learning Repository, Phishing Websites dataset. https://doi.org/10.24432/C51W2X
