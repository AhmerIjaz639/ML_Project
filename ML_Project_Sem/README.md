# ML_Project_GroupXX
## Reproduction and Experimental Evaluation of ML-Based Phishing Website Detection

**Course:** Machine Learning | **Semester:** ________ | **Instructor:** ________
**Group:** ________ | **Roll No(s):** ________

---

## 1. What this project does
We reproduce the **URL-analysis phase (Phase 1)** of the paper below. We train Logistic Regression, Random Forest and SVM on the UCI Phishing Websites dataset using a 75:25 train/test split, then compare our results with the numbers reported in the paper.

We do **not** reproduce the whole two-phase system (Phase 2 content analysis and Phase 3 scoring are out of scope). Our result is an **approximate reproduction** unless the numbers match closely and we can explain why.

## 2. Paper
- **Title:** Phisher Fighter: Website Phishing Detection System Based on URL and Term Frequency-Inverse Document Frequency Values
- **Authors:** E. Sri Vishva and D. Aju
- **Journal:** Journal of Cyber Security and Mobility, Vol. 11, Issue 1, pp. 83-104 (2021)
- **DOI:** https://doi.org/10.13052/jcsm2245-1439.1114
- **Full text:** https://journals.riverpublishers.com/index.php/JCSANDM/article/download/7203/10193
- **Quartile evidence:** see `paper/quartile_evidence.png` (to be added after checking SCImago)

## 3. Dataset
- **UCI Phishing Websites (dataset 327):** https://archive.ics.uci.edu/dataset/327/phishing+websites
- Download steps are in `data/README.md`. The data file is not re-distributed here.

## 4. Folder structure
```
ML_Project_GroupXX/
├── README.md
├── requirements.txt
├── config.yaml
├── data/            dataset + download instructions
├── notebooks/       main runnable notebook
├── src/             optional helper scripts
├── outputs/         logs, figures, result files
├── paper/           paper PDF, quartile evidence, approval form
└── report/          technical report
```

## 5. Setup
Python 3.9 or newer is recommended.

```bash
# 1. (optional) create a virtual environment
python -m venv venv
# Windows:        venv\Scripts\activate
# macOS / Linux:  source venv/bin/activate

# 2. install libraries
pip install -r requirements.txt
```

## 6. How to run
1. Download `Training Dataset.arff` from the UCI page and put it in `data/` (see `data/README.md`).
2. Open the notebook:
   ```bash
   jupyter notebook notebooks/phishing_reproduction.ipynb
   ```
3. Click **Run All**.
4. Outputs are saved to `outputs/` (logs, figures, CSV results).

Settings (random seed, split ratio, repeat seeds, model parameters) are stored in `config.yaml`.

## 7. Method summary
| Step | Detail |
|---|---|
| Data | UCI Phishing Websites, 30 URL-based features, target column `Result` |
| Checks | Missing values, duplicate rows, data types, class distribution |
| Split | 75% train / 25% test (as in the paper) |
| Models | Logistic Regression, Random Forest, SVM (scikit-learn defaults where the paper gives no settings) |
| Metrics | Accuracy, Precision, Recall, F1-score, Confusion Matrix |
| Repeats | 10 random seeds, reported as mean +/- standard deviation |

## 8. Results
Results will be filled in only after the code has been run. No value is assumed.

| Metric | Paper result | Our result (mean +/- std) | Difference | Notes |
|---|---|---|---|---|
| Random Forest accuracy | 96% (Sec. 4.3) / 97% (Sec. 8) | TBD | TBD | Paper gives two different numbers |
| Logistic Regression accuracy | 92% | TBD | TBD | |
| SVM accuracy | Figure 3 only | TBD | TBD | Not stated in paper text |
| Precision / Recall / F1 | Figure 3 only | TBD | TBD | Not stated in paper text |

## 9. Deviations and limitations
Document here (and in the report) every difference from the paper, for example:
- No random seed or hyperparameters given in the paper.
- Preprocessing is only briefly described in the paper.
- Handling of duplicate rows and the choice of the positive class.
- Library versions differ from the original authors.

## 10. Academic integrity
- The paper, dataset and any reused code are cited.
- Any use of AI assistants is disclosed to the instructor.
- No metric is invented or copied without running the code.

## 11. References
1. Vishva, E. S., and Aju, D. (2021). Phisher Fighter: Website Phishing Detection System Based on URL and Term Frequency-Inverse Document Frequency Values. *Journal of Cyber Security and Mobility*, 11(1), 83-104. https://doi.org/10.13052/jcsm2245-1439.1114
2. Dua, D., and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine. https://archive.ics.uci.edu/dataset/327/phishing+websites
