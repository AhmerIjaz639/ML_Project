# Paper facts (source of truth for the code and report)

Paper: Ubing, A. A., Jasmi, S. K. B., Abdullah, A., Jhanjhi, N., Supramaniam, M. (2019).
Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning.
IJACSA 10(1), pp. 252-257. DOI 10.14569/IJACSA.2019.0100133 (open access, CC BY 4.0)
PDF: https://thesai.org/Downloads/Volume10No1/Paper_33_Phishing_Website_Detection.pdf

| Item | What the paper says | Section |
|---|---|---|
| Dataset | UCI Phishing Websites, 30 features + Result (+ ID) | III-A |
| Records used | 5,126 (UCI has 11,055; 5,849 are unique) | IV-A, IV-B |
| Feature selection | Drop Result and ID, then random-forest regressor importance, keep 9 features | III-B |
| Nine features | URL_of_Anchor, SSLfinal_State, Prefix_Suffix, web_traffic, having_Sub_Domain, age_of_domain, Request_URL, Page_Rank, Links_in_tags | III-E |
| Seed and split | SEED 8888, test 0.2 / train 0.8 | III-C, IV |
| Ensemble | 7 models by majority vote: Gaussian NB, SVM, KNN, LR, MLP, Gradient Boosting, RF | III-C |
| Reported ensemble result | accuracy 0.954, precision 0.935, recall 0.959, F1 0.947 (Table IV); text says "up to 95.5%" | III-C, Table IV |
| Reported confusion matrix | 560 / 18 / 29 / 419 (Table III), test total = 1,026 | Table III |
| Experiment A | Individual models on all 30 features, done in Microsoft Azure ML Studio (Table II) | IV-A |
| Hyperparameters | NOT given | - |

## Things in the paper that need care 
1. 5,126 records vs 11,055 on UCI (source of the 5,126 is not explained).
2. Table III prints TP, FN, FP, TN = 560, 18, 29, 419, while Table IV reports precision 0.935,
   recall 0.959, F1 0.947. Taking Table III literally with phishing positive gives
   precision 0.951 / recall 0.969 / F1 0.960. Properly inverting the positive class gives
   precision 0.959 / recall 0.935 / F1 0.947. Thus Table IV's precision and recall are reversed
   relative to the legitimate-positive calculation; the tables do not unambiguously identify
   one consistent positive-class interpretation. Accuracy is 0.954 either way.
3. Fig. 3 caption says 55% phishing / 45% legitimate, but UCI has 4,898 phishing (44.3%) and 6,157 legitimate (55.7%).
4. Feature selection appears to be done on the whole dataset BEFORE the train/test split (possible information leakage).
5. Text says up to 95.5%, Table IV says 0.954.
6. Experiment A models are Azure ML models; only some have a scikit-learn analog.
