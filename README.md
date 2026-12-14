# Machine Learning Project - Group 08

## Reproduction of "Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning"

**Course:** Machine Learning | **Semester:** 5 | **Group:** 08

### Group members

| Name | Student ID |
|---|---|
| Ahmer Ijaz | FA24-BCS-010 |
| Mahum Riaz | FA24-BCS-049 |

## 1. What this project does
We reproduce the experiments of the paper below: feature selection (random forest, 9 features) followed by a 7-model majority-vote ensemble on the UCI Phishing Websites dataset, using the paper's seed (8888) and 80:20 split. We also reproduce the paper's "Experiment A" idea (individual models on all 30 features) using scikit-learn analogs.

Our result is an **approximate reproduction**: the paper reports 5,126 records but the UCI dataset has 11,055, and hyperparameters are not given. Every deviation is listed in `docs/deviations.md`.

## 2. Paper
- **Title:** Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning
- **Authors:** A. A. Ubing, S. K. B. Jasmi, A. Abdullah, NZ Jhanjhi, M. Supramaniam
- **Journal:** International Journal of Advanced Computer Science and Applications (IJACSA), Vol. 10, No. 1, 2019, pp. 252-257
- **DOI:** https://doi.org/10.14569/IJACSA.2019.0100133
- **Full text (open access):** https://thesai.org/Downloads/Volume10No1/Paper_33_Phishing_Website_Detection.pdf
- **Quartile evidence:** `paper/quartile_evidence.png` (see the SCImago listing: https://www.scimagojr.com/journalsearch.php?q=21100867241&tip=sid&clean=0#google_vignette)

## 3. Dataset
- **UCI Phishing Websites (dataset 327):** https://archive.ics.uci.edu/dataset/327/phishing+websites
- DOI: https://doi.org/10.24432/C51W2X
- Dataset file: `data/Training Dataset.arff` (included in this repository); see `data/README.md`.

## 4. Folder structure
```
ML_Project_Group08/
├── README.md  requirements.txt  config.yaml
├── data/        dataset + download instructions
├── notebooks/   file.ipynb
├── src/         pipeline.py, run_all.py
├── outputs/     logs, figures, result files
├── paper/       paper PDF, quartile evidence, reported results, feasibility text
├── report/      technical report
└── docs/        paper facts, deviations, AI disclosure
```

## 5. Setup

### Anaconda
In Anaconda Prompt, activate the environment you want to use, then install the project dependencies into that environment:

```bash
conda activate YOUR_ENV_NAME
python -m pip install -r requirements.txt
```

Replace `YOUR_ENV_NAME` with your Conda environment name (for example, `base`).
If the packages are already installed in that environment, you can skip the
install command.

### VS Code
Open this repository as a folder, then use **Python: Select Interpreter** to
choose the same Conda environment. For `notebooks/file.ipynb`, also select that
environment as the notebook kernel. Open a new VS Code terminal after selecting
the interpreter so the terminal uses the selected environment.

## 6. How to run
From Anaconda Prompt, change to the repository root and run the pipeline:

```bat
cd /d "C:\path\to\ML_Project"
python -m src.run_all
```

In VS Code, run the same command in its terminal. Alternatively, open
`notebooks/file.ipynb`, select the Conda kernel, and run its cell; it launches
the pipeline with the selected kernel's Python interpreter.

Results appear in `outputs/results/`, figures in `outputs/figures/`, and logs
in `outputs/logs/`.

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
| Ensemble accuracy | 0.954 | 0.915 | 0.931 +/- 0.006 | -0.039 | Comparable metric |
| Ensemble precision | 0.935 | 0.914 | 0.935 +/- 0.009 | -0.021 | Arithmetic difference only; paper positive-class convention is ambiguous |
| Ensemble recall | 0.959 | 0.915 | 0.933 +/- 0.009 | -0.044 | Arithmetic difference only; paper positive-class convention is ambiguous |
| Ensemble F1 | 0.947 | 0.914 | 0.934 +/- 0.005 | -0.033 | F1 is unchanged by consistently reversing binary positive class |

**Metric note:** The paper's Table III confusion counts and Table IV precision/recall are internally inconsistent under a proper class-label interpretation. See `docs/paper_facts.md` and the final report; accuracy is comparable, but interpret the paper's precision/recall comparison cautiously.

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
