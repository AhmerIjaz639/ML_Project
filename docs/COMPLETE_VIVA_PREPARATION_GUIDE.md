# Complete Viva Preparation Guide

## Phishing Website Detection with Feature Selection and Ensemble Learning

**Project:** Machine Learning Project, Group 08  
**Paper:** A. A. Ubing et al., “Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning,” IJACSA, Vol. 10, No. 1, 2019, pp. 252–257.  
**Purpose of this guide:** Explain what the repository actually implements, how to run it, what its results mean, and what it does not yet do.

> **Important honesty rule for the viva:** The paper's metrics and our generated metrics are different things. Call the paper numbers “reported results” and the CSV/plots from our code “our reproduction results.” This is an approximate reproduction, not an exact replication.

## How to use this guide

Read Sections 1–9 first for the project story and technical details. Use Section 10 as a quick defense sheet. Section 11 contains 100 practice viva questions with answers and follow-up questions. English is kept simple; Roman Urdu explanations are included alongside the harder ideas.

The guide is based on the checked-in Python code, YAML configuration, ARFF data, paper PDF, project notes, and generated CSV files. Feature descriptions below explain the general concept suggested by each UCI column name. The local repository does **not** contain the feature-definition DOCX or all feature thresholds, so do not claim a precise threshold or exact browser-scraping rule from this guide.

---

## 1. Project in one minute

### The problem

Phishing websites imitate legitimate services to trick visitors into revealing passwords, payment details, or other sensitive information. This project studies whether a machine-learning classifier can distinguish a phishing website from a legitimate website using 30 precomputed website/URL attributes.



### The project objective

1. Load and validate the UCI Phishing Websites ARFF file.
2. Compare three documented versions of the data: all records, unique records, and a deterministic 5,126-row sample.
3. Use the nine feature names listed by the paper.
4. Train seven scikit-learn classifiers and a hard-majority-vote ensemble.
5. Evaluate with accuracy, precision, recall, F1, and confusion counts.
6. Save result CSVs, diagnostic feature rankings, comparisons to paper-reported numbers, and plots.

### The actual scope

The program classifies rows that **already contain extracted features**. It does not accept a URL and scrape a live website. It does not include a browser extension, web application, deployed API, or saved production model. The paper describes scraping the nine features from a URL, but that end-to-end URL collection part is not implemented in this repository.



---

## 2. Research paper: method and claims

### What the paper proposes

The 2019 paper describes this broad method:

1. Start with the UCI Phishing Websites data and 30 predictor attributes.
2. Use a random-forest regressor (the paper calls it RFG in places) to rank features.
3. Keep the nine feature names identified in the paper.
4. Train seven models: Gaussian Naive Bayes, SVM, KNN, Logistic Regression, MLP neural network, Gradient Boosting, and Random Forest.
5. Combine their predictions by majority vote.
6. Report a seed of 8888 and a 0.8 training / 0.2 test split.

The paper also describes an individual-model comparison using Microsoft Azure Machine Learning Studio on 30 features, and a proposed ensemble experiment using nine features. The full local paper PDF is [here](../paper/Phishing_Website_Detection_An_Improved_Accuracy_th.pdf); the repository's concise extracted facts are in [paper_facts.md](paper_facts.md).

### Paper-reported claims (not our experiment results)

| Result in paper | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Proposed seven-model ensemble, nine features | 0.954 | 0.935 | 0.959 | 0.947 |
| Azure boosted decision tree, 30 features | 0.973 | 0.985 | 0.956 | 0.970 |
| Azure decision forest, 30 features | 0.969 | 0.982 | 0.949 | 0.966 |
| Azure decision jungle, 30 features | 0.952 | 0.942 | 0.956 | 0.949 |
| Azure locally deep SVM, 30 features | 0.966 | 0.972 | 0.953 | 0.963 |
| Azure neural network, 30 features | 0.962 | 0.964 | 0.953 | 0.959 |
| Azure logistic regression, 30 features | 0.930 | 0.924 | 0.924 | 0.924 |
| Azure averaged perceptron, 30 features | 0.926 | 0.916 | 0.924 | 0.920 |
| Azure Bayes point machine, 30 features | 0.925 | 0.912 | 0.926 | 0.919 |
| Azure SVM, 30 features | 0.920 | 0.913 | 0.913 | 0.913 |

These are copied from the paper into [paper_reported_results.csv](../paper/paper_reported_results.csv). They are reference values, not scores calculated by our code.

### Important nuance about the paper's claim

The paper says the ensemble reaches “up to 95.5%” (its table reports 0.954). But the same paper's Table II reports some individual Azure models above 0.954, including boosted decision tree at 0.973 and decision forest at 0.969. The paper's conclusion itself acknowledges the proposed ensemble does not outperform every individual/ensemble model. A careful defense is: **the paper reports that the proposed ensemble outperformed most of the listed comparisons, not all of them.**

### Confusion-matrix inconsistency in the paper

The paper prints Table III counts as **560, 18, 29, 419** beneath headings TP, FN, FP, TN. Taken literally with phishing as the positive class, these counts do not yield the paper's Table IV metrics. The Table IV metrics are reproduced by interpreting the actual counts as:

| TN | FP | FN | TP | Test records |
|---:|---:|---:|---:|---:|
| 560 | 29 | 18 | 419 | 1,026 |

For phishing as positive:

- Precision = 419 / (419 + 29) = 0.9353
- Recall = 419 / (419 + 18) = 0.9588
- Accuracy = (419 + 560) / 1,026 = 0.9542
- F1 = 2 × precision × recall / (precision + recall) ≈ 0.947

The repository includes a unit test for this arithmetic in [test_pipeline.py](../tests/test_pipeline.py). In a viva, explain that the headings/count order in the paper appears inconsistent with the reported metrics; do not silently repeat the printed labels as if they were unambiguous.

---

## 3. Dataset and all 30 input features

### What is in the local dataset?

The file is [`data/Training Dataset.arff`](../data/Training%20Dataset.arff), an ARFF file from the UCI Phishing Websites dataset (dataset 327; DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X)).

The checked-in ARFF has:

- 11,055 rows.
- 30 predictor columns plus the `Result` target.
- No `id` column in the checked-in file. The loader still drops an ID column if one exists.
- 5,849 unique complete rows after duplicate removal.
- Target values `-1` and `+1`.
- In the code, `-1` means phishing and is converted to positive class `1`; `+1` means legitimate and becomes `0`.
- Original class counts: 4,898 phishing and 6,157 legitimate.



### The 30 predictors

The following are concept-level explanations based on the column names and the paper's descriptions. The precise dataset cut-offs/encoding rules are not included in this repository. Values are categorical codes, generally from `-1`, `0`, and `+1`; **do not assume that +1 always means safe for every feature**.

| # | Dataset column (exact spelling) | Plain-language concept | Roman Urdu |
|---:|---|---|---|
| 1 | `having_IP_Address` | Whether the address uses an IP address instead of an ordinary domain name. | Kya website address domain ke bajaye seedha IP number use karta hai. |
| 2 | `URL_Length` | Whether the URL is unusually short/long under the dataset's rule. | URL ki lambai normal range se chhoti ya lambi hai ya nahi. |
| 3 | `Shortining_Service` | Whether a URL-shortening service is involved. The dataset spelling is `Shortining_Service`. | Kya bit.ly jaisi link-shortening service istemal hui. |
| 4 | `having_At_Symbol` | Whether the URL contains an `@` symbol, which can obscure the host portion. | URL mein `@` symbol hai jo asal host ko chhupa sakta hai ya nahi. |
| 5 | `double_slash_redirecting` | Whether a suspicious double-slash pattern is present after the protocol/host portion. | Kya URL mein double slash ka pattern suspicious redirect dikha sakta hai. |
| 6 | `Prefix_Suffix` | Whether a hyphen/prefix-suffix pattern in the domain is flagged. | Kya domain ke lafzon ke darmiyan hyphen/prefix-suffix pattern flag hota hai. |
| 7 | `having_Sub_Domain` | The subdomain pattern/count category. | Domain se pehle kitne ya kis qisam ke subdomain parts hain. |
| 8 | `SSLfinal_State` | The SSL/TLS state category represented in the dataset. | Website ke SSL/TLS certificate ki category. |
| 9 | `Domain_registeration_length` | Domain-registration-length category; note the source spelling `registeration`. | Domain kitni muddat ke liye register hai, uski category. |
| 10 | `Favicon` | Whether the favicon's use/location is considered suspicious by the feature rule. | Browser tab ke icon ka source ya use suspicious hai ya nahi. |
| 11 | `port` | Whether the port usage is flagged. | Website connection mein port ka istemal flag hota hai ya nahi. |
| 12 | `HTTPS_token` | Whether “https” is used in a suspicious part of the domain/URL. | Kya `https` lafz URL ke aise hissa mein hai jo user ko gumrah kare. |
| 13 | `Request_URL` | Whether page resources are requested from outside the page's domain. | Page ki images ya doosre resources kisi bahar ke domain se aate hain ya nahi. |
| 14 | `URL_of_Anchor` | Whether anchor/link destinations are suspicious or point away from the expected domain. | Page ke clickable links asal website ke bajaye suspicious jagah le jate hain ya nahi. |
| 15 | `Links_in_tags` | Whether links in HTML tags are suspicious. | HTML tags mein diye gaye links suspicious ya external hain ya nahi. |
| 16 | `SFH` | Server Form Handler: where a page's form submits its information. | Form user ki information kis server ya address par bhejta hai. |
| 17 | `Submitting_to_email` | Whether form data is submitted using an email-related mechanism. | Kya form ka data email ke zariye bhejne ka mechanism use karta hai. |
| 18 | `Abnormal_URL` | Whether the URL/host has an abnormal or inconsistent structure under the dataset rule. | URL ya host ka structure dataset ke rule ke mutabiq unusual hai ya nahi. |
| 19 | `Redirect` | Redirect behaviour/category. | Website kitne ya kis qisam ke redirects karti hai, uski category. |
| 20 | `on_mouseover` | Whether mouse-over behaviour changes or obscures the displayed destination. | Mouse link par le jane se status ya dikhaya gaya address badalta hai ya nahi. |
| 21 | `RightClick` | Whether right-click behaviour is disabled or restricted. | Kya website right-click ko band ya restrict karti hai. |
| 22 | `popUpWidnow` | Popup-window behaviour; the dataset uses the misspelling `Widnow`. | Kya website popup window ka suspicious tareeqe se istemal karti hai. |
| 23 | `Iframe` | Whether iframe use is flagged. | Kya page iframe embed karta hai aur uska istemal flag hota hai. |
| 24 | `age_of_domain` | Domain-age category. | Domain kitna purana hai, uski category. |
| 25 | `DNSRecord` | Whether a DNS record is present/valid under the dataset feature rule. | Domain ka DNS record maujood ya valid hai ya nahi. |
| 26 | `web_traffic` | Website-traffic/rank category. | Website ke traffic ya popularity ki category. |
| 27 | `Page_Rank` | Page-rank category. | Page ki rank category. |
| 28 | `Google_Index` | Whether the site/page is indexed by Google under the data rule. | Kya Google ne site/page ko index kiya hai. |
| 29 | `Links_pointing_to_page` | Category for the number/pattern of links pointing to a page. | Is page ki taraf aane wale links ki tadaad ya pattern category. |
| 30 | `Statistical_report` | Whether statistical/reputation reports flag the site. | Kya reputation ya statistical reports site ko flag karti hain. |

### Why these features can be useful

They represent different signals: URL structure, domain identity/age, HTTPS and DNS properties, HTML/page behaviour, and external reputation. A suspicious long URL alone is weak evidence; a combination of a suspicious URL, unusual anchors, an untrusted certificate state, and an old/poor reputation signal may be more informative.

**Real-world example (illustrative, not a live scan):** Imagine a login page whose URL imitates a bank, uses a misleading subdomain, sends form data to an unrelated host, and has suspicious anchor links. Those observations could correspond to several feature values. The classifier combines them. Our program does not collect those observations from a live URL; another extractor would have to provide them.

### Target-label encoding

The ARFF target is not already in the convention used by the metrics. The loader maps:

| ARFF `Result` | Meaning | Model target |
|---:|---|---:|
| -1 | Phishing | 1 (positive class) |
| +1 | Legitimate | 0 (negative class) |

This orientation matters: precision and recall below treat phishing as the positive class.


---

## 4. Preprocessing, feature selection, and data variants

### Loading and validation

`load_dataset` in [`pipeline.py`](../src/pipeline.py#L54) reads ARFF with SciPy, converts the record table into a pandas DataFrame, decodes byte strings, and converts all columns to numeric values. It finds `Result` and a possible ID column case-insensitively. It then verifies the target has exactly `{-1, +1}`, maps labels, and raises an error if features/labels are missing.

There is **no** one-hot encoding, missing-value imputation, text tokenization, or standardization. The ARFF columns are already numeric categorical codes. The loader fails loudly on unexpected nonnumeric values or missing values rather than inventing replacements.

### Data variants actually run

Configuration is in [`config.yaml`](../config.yaml):

| Run | Operation | Rows | Legitimate | Phishing | Purpose |
|---|---|---:|---:|---:|---|
| `A_full_data` | Use all source rows; do not remove duplicates | 11,055 | 6,157 | 4,898 | Main data-volume baseline |
| `B_no_duplicates` | Remove duplicate complete rows | 5,849 | 2,830 | 3,019 | Unique-row sensitivity run |
| `C_paper_size_subsample` | Remove duplicates, then sample 5,126 with seed 8888 | 5,126 | 2,479 | 2,647 | Approximate paper-size run |

These counts are in [`dataset_summary.csv`](../outputs/results/dataset_summary.csv). Run C removes 5,206 repeated rows and then samples 723 of the remaining unique rows away.

**Important:** The paper says it used 5,126 records but does not explain how those rows were selected. Our deterministic random sample of 5,126 from the 5,849 unique records is a reproducible approximation, not proof that we have the exact paper subset.

### The nine feature names

The configured feature list is:

1. `URL_of_Anchor`
2. `SSLfinal_State`
3. `Prefix_Suffix`
4. `web_traffic`
5. `having_Sub_Domain`
6. `age_of_domain`
7. `Request_URL`
8. `Page_Rank`
9. `Links_in_tags`

The code checks these columns exist and that there are nine configured names. It **does not choose the top nine from the current data**. Instead, it uses the nine names explicitly identified by the paper. This stabilizes the reproduction against changes in random forest ranking.

### What the feature-importance calculation does

`feature_importance` trains `RandomForestRegressor(random_state=8888)` on all 30 columns and the binary target, then records impurity-based `feature_importances_`. This is a diagnostic ranking. In `run_all.py`, that ranking is written to CSV and plotted, but the model input list comes from `get_paper_features`, not from slicing the ranking's first nine rows.

For Run C, the diagnostic rank order puts the paper features at ranks 1, 2, 3, 4, 5, 6, 10, 11, and 13. This is visible in [`feature_importance.csv`](../outputs/results/feature_importance.csv). Thus, accurately say:

> “We use the paper's named nine features for the classifiers and separately calculate importance rankings for analysis. We do not dynamically select the top nine.”

### Split

For the seed-8888 experiment, `train_test_split` receives `test_size=0.2` and `random_state=8888`. The call does **not** specify `stratify=target`; therefore, the 80/20 split is random but not stratified. For Run C, scikit-learn produces 1,026 test rows (because a floating test fraction is rounded up), leaving 4,100 training rows.



### Leakage caveat

The paper's feature selection is described before the model split, which can use information from records later called “test.” Our implementation follows the paper's stated names rather than learning the selected names from the test split. However, the diagnostic importance ranking is computed on each complete data variant before its train/test split. Do not present that diagnostic ranking as a test-independent feature-selection result. A stronger new study would fit feature selection inside each training fold only.

---

## 5. Architecture and execution flow

### Repository components

| Path | Role |
|---|---|
| [`config.yaml`](../config.yaml) | Seeds, split, sample size, features, variants, and model parameters. |
| [`src/pipeline.py`](../src/pipeline.py) | Data loading, label mapping, variants, feature ranking, model building, metrics. |
| [`src/run_all.py`](../src/run_all.py) | Runs experiments, repeats, CV, comparisons, and main plots. |
| [`src/make_paper_tables.py`](../src/make_paper_tables.py) | Reads generated CSVs and creates paper-style result tables/figures; it does not train models. |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | Four focused checks for dataset counts/labels, variants, selected names, and paper metric arithmetic. |
| [`paper/paper_reported_results.csv`](../paper/paper_reported_results.csv) | Transcribed paper metrics with source/note columns. |
| `outputs/results/` | Generated CSV metrics, dataset summary, feature rankings, and comparison. |
| `outputs/figures/` | Generated feature-importance, confusion-matrix, and paper-style plots. |
| `outputs/logs/run_all.log` | Run progress messages. |

### Why these technologies and libraries?

| Technology/library | Why it is present | Actual use / important qualification |
|---|---|---|
| Python | Main implementation language with a mature data-science ecosystem. | Runs both experiment modules from the project root. |
| pandas | Named, labelled tabular data is convenient for feature selection and result tables. | Used for ARFF records after parsing, duplicate removal, metrics tables, and CSV input/output. |
| NumPy | Standard numerical-array utilities. | Used to number sorted feature-importance ranks; scikit-learn also relies on numerical arrays. |
| SciPy | Provides scientific-data utilities. | Specifically `scipy.io.arff.loadarff` parses the supplied ARFF dataset. |
| scikit-learn | Consistent, tested interfaces for fitting and evaluating classifiers. | Supplies seven algorithms, hard voting, metrics, train/test splitting, and CV. |
| PyYAML | Reads human-editable YAML settings. | Loads `config.yaml`; values are checked at the relevant use sites. |
| Matplotlib | Static figures can be saved as PNG files. | Uses the `Agg` backend for non-interactive/headless runs. |
| Jupyter | Supports notebook workflows in VS Code. | Listed as a dependency for notebook use; the command-line Python modules are the primary pipeline. |
| seaborn | General statistical visualization library. | Present in `requirements.txt`, but the checked-in Python scripts currently use Matplotlib directly and do not call seaborn. |
| Python standard library | File paths, type hints, logging, and tests need no extra package. | `pathlib`, `typing`, `logging`, and `unittest` are used in source/tests. |

### Flowchart

```text
Training Dataset.arff
        |
        v
SciPy ARFF reader -> pandas table -> numeric/label validation
        |
        +--> map Result: -1 phishing -> 1; +1 legitimate -> 0
        |
        +--> create A (full), B (unique), C (unique + 5,126 sample)
        |
        +--> calculate RandomForestRegressor importance (diagnostic CSV/plot)
        |
        v
Use the nine feature names listed by the paper
        |
        +--> seed-8888 80/20 split for each A/B/C run
        |       |
        |       +--> fit seven individual sklearn models
        |       +--> fit seven-model hard-voting classifier
        |       +--> calculate metrics and confusion counts
        |
        +--> Run A individual-model baseline using all 30 features
        |
        +--> Run C repeated seeds 0-9 and 5-fold stratified CV
        |
        v
CSV results + plots + comparison with paper-reported CSV
        |
        v
src.make_paper_tables reads those CSVs and creates additional tables/figures
```

### How to run

Use the Conda environment selected in Anaconda Prompt or VS Code, and run commands from the repository root:

```powershell
python -m src.run_all
python -m src.make_paper_tables
```

The second command requires the CSV files created by the first command. The first trains models; the second only formats saved results. The notebook under `notebooks/` launches the main experiment using its active kernel, but these terminal commands are the clearest reproducible route.



---

## 6. Python code walkthrough (line-by-line by code block)

The references below point to the current source line ranges. The explanations group blank lines and closely related statements together; each executable block is covered.

### `src/pipeline.py`

See [`pipeline.py`](../src/pipeline.py).

| Lines | What the code does | Why it is there |
|---|---|---|
| 1–3 | Module description and future annotations. | Documents the module; postponed annotations keep type-hint evaluation simple. |
| 5–6 | Imports `Path` and `Any`. | Paths should work independently of the caller's current folder; `Any` types flexible YAML config values. |
| 8–11 | Imports NumPy, pandas, YAML, and SciPy's ARFF reader. | NumPy creates importance ranks; pandas represents data; YAML loads settings; SciPy reads this dataset format. |
| 12–27 | Imports scikit-learn estimators, metrics, and model classes. | Uses the library's established implementations instead of writing algorithms from scratch. |
| 32 | Sets `PROJECT_ROOT` based on this source file's location. | Makes data/output paths stable when run as a Python module. |
| 33–42 | `MODEL_TYPES` maps config keys to seven sklearn classifier classes. | One consistent registry lets the same builder construct individuals and the ensemble. |
| 44–52 | `load_config` reads YAML safely and checks it is a mapping. | Keeps experiment numbers out of hard-coded code and fails clearly on invalid configuration. |
| 54–86 | `load_dataset` checks the path, parses ARFF, decodes bytes, converts columns to numeric, finds target/ID, validates labels, maps phishing to 1, and rejects missing/empty data. | Prevents silently training on malformed input and sets one explicit positive class. |
| 88–112 | `make_dataset_variants` joins target to features, applies configured deduplication and optional seeded sampling, resets row indices, then separates X and y. | Creates A/B/C from the same raw input in a repeatable way. |
| 114–125 | `get_paper_features` reads the exact configured paper list, validates names and count, and returns it. | Uses paper-listed features rather than an unstable data-derived top-nine list. |
| 127–136 | `feature_importance` fits a seeded random-forest regressor and returns sorted importance/rank values. | Produces a diagnostic ranking table; it is not the source of the model's nine-column list. |
| 139–150 | `build_models` checks all seven model keys exist, copies configured parameters, injects a seed when the estimator supports `random_state`, and instantiates each classifier. | Reproducible stochastic estimators, while preserving library defaults for unspecified settings. |
| 152–156 | `build_ensemble` wraps those named estimators in `VotingClassifier(voting="hard")`. | Makes class-label votes, not averaged probabilities. |
| 158–180 | `calculate_metrics` constructs a fixed-label confusion matrix and returns accuracy, positive-class precision/recall/F1, and integer TN/FP/FN/TP counts. | Fixes phishing as positive even if a particular split's class ordering differs. |

**Key call, simplified:**

```python
ensemble = build_ensemble(config, seed=8888)
ensemble.fit(x_train, y_train)
predictions = ensemble.predict(x_test)
```

This snippet describes the estimator lifecycle; the actual pipeline saves evaluation metrics and does not export a trained model file.

**Runnable miniature example (from the repository root):**

```python
from pathlib import Path

from sklearn.model_selection import train_test_split
from src.pipeline import (
    build_ensemble,
    get_paper_features,
    load_config,
    load_dataset,
    make_dataset_variants,
)

config = load_config()
data_path = Path(config["data_path"])
features, target = load_dataset(
    data_path,
    config["target_column"],
    config["id_column"],
)
variants = make_dataset_variants(features, target, config)
x, y = variants["C_paper_size_subsample"]
x = x[get_paper_features(features, config)]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=config["test_size"], random_state=config["paper_seed"]
)
model = build_ensemble(config, config["paper_seed"])
model.fit(x_train, y_train)
print(model.predict(x_test[:5]))
```

This is illustrative fitting code, not a quoted output. It should be run from the repository root so the relative dataset path resolves. The complete project runner also creates output folders, evaluates all configured models, and writes results.

### `src/run_all.py`

See [`run_all.py`](../src/run_all.py).

| Lines | What the code does |
|---|---|
| 1–26 | Imports logging, paths, non-interactive Matplotlib, pandas, split/CV helpers, and functions from `pipeline.py`. `Agg` lets plots be written on machines without a GUI. |
| 28 | Declares the four metric names used consistently in output and cross-validation. |
| 31–50 | `_fit_and_score`: fits an estimator on training data, predicts the test rows, delegates metric calculation, and returns the metrics plus predictions. |
| 53–59 | `_split`: applies the configured random 80/20 split and seed. It does not stratify. |
| 62–77 | `_write_feature_importances`: calculates full-variant diagnostic rankings for each dataset version, tags which features are paper-listed/used, concatenates, and writes CSV. |
| 80–99 | `_save_confusion_matrix`: arranges cells as `[[TN, FP], [FN, TP]]`, labels axes, writes PNG, and closes the plot. |
| 102–111 | `_save_importance_plot`: plots top 15 rows of Run C's ranking and colors listed paper features differently. |
| 114–137 | `_make_comparison`: reads the paper CSV, filters the ensemble metrics, finds the matching Run C seed result, merges on metric, computes `reproduction - paper`, and writes CSV. |
| 141–164 | `run` loads config, creates output directories, configures log output, loads data, creates variants, and resolves feature names. |
| 166–188 | Counts original/unique rows and writes the dataset summary, including class counts and rows removed. |
| 190–218 | For each A/B/C run, splits the nine configured features, fits/scores seven individual models, then fits/scores the hard-voting ensemble. |
| 219–223 | Saves the seed-8888 confusion-matrix image for Run C. |
| 224–246 | On full-data Run A only, separately evaluates each individual model using all 30 features; then saves all seed-8888 results. No all-30-feature ensemble row is added. |
| 248–266 | Runs the Run C ensemble again for each configured seed 0–9 and saves row-level metrics and mean/sample-standard-deviation summary. |
| 268–289 | Runs five-fold stratified CV on Run C with shuffle and seed 8888, computes each metric's mean and sample standard deviation, and writes CSV. |
| 291–304 | Writes paper comparison and importance figure, logs completion, and prints output folders. |
| 306–307 | Calls `run()` only when invoked as `python -m src.run_all`, not when imported as a module. |

### `src/make_paper_tables.py`

See [`make_paper_tables.py`](../src/make_paper_tables.py).

| Lines | What the code does |
|---|---|
| 1–31 | Explains this script only formats existing experiment outputs; imports plotting and pandas and selects non-GUI rendering. |
| 33–50 | Defines project/results/figures paths, run names, and human-readable model labels. |
| 53–61 | `_read` loads a named CSV and raises a helpful error if `run_all` has not created it. |
| 63–73 | `_pick_run` filters a selected run, rejects empty results, orders models, and adds readable names. |
| 75–85 | `_confusion_table` arranges output columns as TP, FN, FP, TN to match the paper-style presentation. |
| 88–95 | `_metric_table` selects four metrics and rounds the display table to three decimals. The underlying result CSV keeps full precision. |
| 97–121 | `_save_table` saves a CSV and a black-and-white PNG table. |
| 124–141 | `_fig3_class_distribution` plots phishing/legitimate proportions for the three data variants. |
| 143–159 | `_fig4_importance` plots all Run C feature importances and marks the paper's nine features. |
| 161–182 | `_fig5_accuracy` compares 30-feature Run A individual accuracies with nine-feature Run C individual/ensemble accuracies. |
| 185–241 | `run` reads the prior outputs, creates all-feature and nine-feature confusion/metric tables, ensemble tables, and three paper-style figures. |
| 243–244 | Runs the formatter only when called as a module. |

### Configuration and tests

[`config.yaml`](../config.yaml) is the source for seed 8888, `test_size: 0.2`, nine feature names, 5,126-row sample, seed list 0–9, five CV folds, input path, target name, run variants, and model options. Logistic Regression and MLP have `max_iter: 1000`; other unspecified parameters use the installed scikit-learn defaults.

| Setting | Current value | Why it is used |
|---|---|---|
| `paper_seed` | 8888 | Matches the paper's stated seed for its principal experiment. |
| `test_size` | 0.2 | Matches the paper's 20% test / 80% train proportion. |
| `n_selected_features` | 9 | Checks that the configured paper list contains nine columns. |
| `repeat_seeds` | 0 through 9 | Extra variability check added by this project; not the paper's main result. |
| `cv_folds` | 5 | Extra stratified cross-validation check; not the paper's reported evaluation. |
| `subsample_size` | 5,126 | Matches the paper's stated row count, but not a known original sample. |
| `subsample_seed` | 8888 | Makes our approximation of that sample repeatable. |
| `data_path` | `data/Training Dataset.arff` | Points to the dataset file included in this repository. |
| `target_column` | `Result` | Names the label column in the ARFF. |
| `id_column` | `id` | A case-insensitive ID field is dropped if present; it is absent in this ARFF. |
| `paper_features` | The nine names above | Mirrors the feature names identified by the paper. |
| `runs` | A, B, C as described above | Makes the full, duplicate-free, and paper-size variants explicit. |
| `models` | Seven entries; LR/MLP max iterations 1,000 | Uses paper's model families; defaults fill unreported settings. |

[`test_pipeline.py`](../tests/test_pipeline.py) verifies the dataset shape/class orientation, A/B/C row counts, feature names, and paper Table III/IV arithmetic. Four tests are useful regression checks, but they do not prove that the paper's unrecorded sample selection or Azure models have been reproduced.

**Roman Urdu:** `pipeline.py` data aur models ke helper functions rakhta hai, jab ke `run_all.py` tamam experiments chalata hai. `make_paper_tables.py` sirf pehle se banay results ko tables/graphs mein sajata hai. Tests kuch bunyadi assumptions check karte hain, exact paper reproduction prove nahi karte.

### Notebook code

The current [`notebooks/file.ipynb`](../notebooks/file.ipynb) contains one launcher cell:

1. `import os` supplies working-directory control.
2. `import subprocess` runs the project module as a child process.
3. `import sys` supplies the active kernel's Python executable.
4. `os.chdir(r"C:\Users\ARHAM IJAZ\ML_Project")` changes to a machine-specific absolute path.
5. `subprocess.run([sys.executable, "-m", "src.run_all"], check=True)` runs the experiment under the notebook's Python and raises an error if it fails.

That hard-coded folder is specific to the current machine. On another computer, update that path or run the documented terminal command from the cloned repository root. The notebook runs `run_all`; it does not itself generate paper-style tables unless `src.make_paper_tables` is run separately.

---

## 7. The seven models and majority vote

All model names and constructors are in [`pipeline.py`](../src/pipeline.py#L33). The paper does not publish full hyperparameters. The implementation therefore uses sklearn defaults except for configured iteration limits and random seeds.

| Model | Simple idea | Why include it? | Main weakness / caution |
|---|---|---|---|
| Gaussian Naive Bayes | Uses Bayes' rule with a conditional-independence assumption and Gaussian likelihoods. | Fast, simple probabilistic baseline. | Website indicators are not truly independent; categorical codes are not necessarily Gaussian. |
| SVM (`SVC`) | Finds a separating boundary with a large margin; sklearn default kernel is RBF. | Can model nonlinear boundaries on relatively small datasets. | Sensitive to C/kernel/gamma; no probability output by default; scaling can matter. |
| KNN | Predicts from the majority class among the nearest training examples; current defaults use 5 neighbours. | Intuitive local-pattern baseline. | Prediction can be slow; distance and scaling choices matter; similar rows can dominate. |
| Logistic Regression | Models class probability using a sigmoid/logistic function of a weighted feature sum. | Interpretable linear baseline; efficient. | A linear boundary may underfit nonlinear relationships. |
| MLP Neural Network | Learns nonlinear transformations through a hidden layer; sklearn default has one 100-unit hidden layer. | Captures interactions and nonlinear patterns. | Needs tuning; may be unstable and opaque; iteration limit does not guarantee convergence. |
| Gradient Boosting | Adds shallow trees sequentially, each correcting errors of previous trees. | Strong nonlinear tabular-data model. | Can overfit with poor tuning; sequential fitting is less parallel than a forest. |
| Random Forest | Averages/votes across trees trained with randomized samples/features. | Robust nonlinear baseline and feature importance support. | Can use more memory; importance measures can be biased and do not prove causation. |

### Parameters actually used in the inspected sklearn environment

The current interpreter reports scikit-learn 1.9.1. The repository does not pin this version in `requirements.txt`; the parameters below describe that inspected environment, not a guarantee about every machine or the historical environment that generated a CSV.

| Model | Parameters explicitly set by project | Relevant defaults observed |
|---|---|---|
| Gaussian NB | No project-specific parameter | `var_smoothing=1e-9` |
| SVM | Random state is passed if exposed; with probability disabled it does not affect ordinary `SVC` fitting | `kernel='rbf'`, `C=1.0`, `gamma='scale'` |
| KNN | None | `n_neighbors=5`, uniform weights, Euclidean distance (`p=2`) |
| Logistic Regression | `max_iter=1000`, seeded `random_state` | `C=1.0`, `solver='lbfgs'` |
| MLP | `max_iter=1000`, seeded `random_state` | one 100-node hidden layer, ReLU, Adam |
| Gradient Boosting | Seeded `random_state` | 100 estimators, learning rate 0.1, max depth 3 |
| Random Forest | Seeded `random_state` | 100 trees, `max_features='sqrt'`, unlimited tree depth |

The config has no dedicated `n_estimators`, SVM kernel, class weights, threshold, or tuning search. Do not claim those were optimized.

### What hard voting means

Each fitted classifier outputs a class, 0 (legitimate) or 1 (phishing). For seven models:

\[
\hat{y}_{vote} =
\begin{cases}
1, & \text{if at least 4 models predict phishing}\\
0, & \text{otherwise}
\end{cases}
\]

There cannot be a 3.5-to-3.5 tie with seven binary predictions. `VotingClassifier(voting="hard")` performs class voting. It does not average calibrated probabilities or learn a meta-classifier.



**Example (illustrative):** If predictions are `[1, 1, 0, 1, 0, 1, 0]`, four vote phishing and the ensemble returns 1. The result is a vote, not a claim that the website is “57% phishing.”

### Why use an ensemble?

Different algorithms may make different errors. Voting can reduce reliance on one model if their errors are sufficiently diverse. But voting is not guaranteed to beat the best member: correlated errors and weak models can make an ensemble worse. In our Run C result, Random Forest scored 0.925 accuracy while the ensemble scored 0.915, so this dataset/run demonstrates that an ensemble is not automatically superior.

---

## 8. Evaluation metrics with a worked example

The implementation calls sklearn metrics in [`calculate_metrics`](../src/pipeline.py#L158). It uses label 1 (phishing) as positive and constructs confusion-matrix order with labels `[0, 1]`.

| Actual \ Predicted | Legitimate 0 | Phishing 1 |
|---|---:|---:|
| Legitimate 0 | TN | FP |
| Phishing 1 | FN | TP |

- **TP:** phishing site correctly classified as phishing.
- **TN:** legitimate site correctly classified as legitimate.
- **FP:** legitimate site incorrectly flagged as phishing (false alarm).
- **FN:** phishing site incorrectly missed and called legitimate (dangerous miss).

### Formulas

\[
\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}
\]

\[
\text{Precision}=\frac{TP}{TP+FP}
\qquad
\text{Recall}=\frac{TP}{TP+FN}
\]

\[
\text{F1}=2\frac{\text{Precision}\times\text{Recall}}
{\text{Precision}+\text{Recall}}
\]

`zero_division=0` is passed to precision/recall/F1 so an undefined denominator is reported as zero rather than causing a warning/undefined value.

### Run C ensemble worked example (actual generated values)

Generated confusion counts: TN=474, FP=44, FN=43, TP=465; test total=1,026.

- Accuracy = (465 + 474) / 1,026 = 0.9152.
- Precision = 465 / (465 + 44) = 0.9136.
- Recall = 465 / (465 + 43) = 0.9154.
- F1 ≈ 0.9145.

These values match the full-precision Run C row in [`seed_8888_metrics.csv`](../outputs/results/seed_8888_metrics.csv), and rounded values in [`paper_table_IV_ensemble_metrics.csv`](../outputs/results/paper_table_IV_ensemble_metrics.csv).



### Which metric matters most?

It depends on the cost of each mistake. If missing a phishing page is especially costly, emphasize recall and monitor FN. If blocking legitimate services is costly, precision and FP matter. Accuracy alone can mislead when classes are imbalanced or error costs differ. Here class balance is not extremely skewed, but the operational costs are still different.

---

## 9. Experiments, outputs, and exact observed results

### Experiment design in `run_all.py`

1. **A/B/C seed-8888, nine-feature evaluation:** Seven individual models and their hard-voting ensemble are run on each configured variant.
2. **Run A full-feature baseline:** The seven individual models are also evaluated on all 30 features using full data. This resembles the paper's Azure individual-model experiment in purpose, but not in platform/algorithm.
3. **Run C repeated splits:** The ensemble is evaluated using seeds 0–9. These are extra stability checks, not values reported by the paper.
4. **Run C five-fold CV:** `StratifiedKFold(shuffle=True, random_state=8888)` provides another stability estimate. It is an extra project analysis.
5. **Formatting:** `python -m src.make_paper_tables` formats results already written by the training script. It does not refit classifiers.

### Run C individual model results

Values below are rounded from our generated nine-feature Run C results. These are **our sklearn results**; they are not the Azure numbers from the paper.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.624 | 0.568 | 1.000 | 0.725 |
| SVM | 0.904 | 0.922 | 0.880 | 0.900 |
| KNN | 0.904 | 0.902 | 0.904 | 0.903 |
| Logistic Regression | 0.897 | 0.907 | 0.882 | 0.894 |
| MLP | 0.914 | 0.912 | 0.915 | 0.914 |
| Gradient Boosting | 0.913 | 0.913 | 0.911 | 0.912 |
| Random Forest | 0.925 | 0.925 | 0.923 | 0.924 |
| **Hard-vote ensemble** | **0.915** | **0.914** | **0.915** | **0.914** |

Gaussian NB's 1.000 recall means it classified every phishing case in this test split as phishing, but it also made 386 false-positive predictions. Its precision and accuracy are low. This is an excellent viva example of why “recall is 100%” alone does not mean “the classifier is excellent.”

### 30-feature Run A individual comparison

This is our 11,055-row Run A, not the paper's 5,126-row Azure experiment. Its 20% test set has 2,211 rows, so the scores below are a useful local baseline but should not be compared as if the data split and platform were identical to the paper.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.600 | 0.526 | 0.999 | 0.689 |
| SVM | 0.953 | 0.959 | 0.935 | 0.947 |
| KNN | 0.944 | 0.939 | 0.934 | 0.937 |
| Logistic Regression | 0.929 | 0.926 | 0.912 | 0.919 |
| MLP | 0.966 | 0.957 | 0.967 | 0.962 |
| Gradient Boosting | 0.948 | 0.953 | 0.930 | 0.941 |
| Random Forest | 0.973 | 0.978 | 0.961 | 0.970 |

The local 30-feature Random Forest score (0.973) happens to be close to the paper's Azure boosted-tree accuracy (0.973), but these are different algorithms and experiments; equal rounded accuracies do not make them equivalent.

### Paper comparison: Run C ensemble

| Metric | Paper report | Our Run C, seed 8888 | Difference (ours - paper) |
|---|---:|---:|---:|
| Accuracy | 0.954 | 0.9152 | -0.0388 |
| Precision | 0.935 | 0.9136 | -0.0214 |
| Recall | 0.959 | 0.9154 | -0.0436 |
| F1 | 0.947 | 0.9145 | -0.0325 |

Source: [`paper_comparison.csv`](../outputs/results/paper_comparison.csv). This is a real result, not a result to hide. Our one-seed reproduction is below the paper's reported values on all four listed metrics.

### Repeat and cross-validation results

| Evaluation | Accuracy mean ± SD | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD |
|---|---:|---:|---:|---:|
| Run C, seeds 0–9 | 0.9314 ± 0.0056 | 0.9346 ± 0.0086 | 0.9328 ± 0.0089 | 0.9336 ± 0.0052 |
| Run C, 5-fold stratified CV | 0.9259 ± 0.0110 | 0.9307 ± 0.0180 | 0.9256 ± 0.0077 | 0.9281 ± 0.0103 |

The mean across extra seeds is not the same experiment as the paper's one seed 8888. It must not replace the seed-8888 comparison. Standard deviation is sample standard deviation for the generated pandas/scipy calculations; CV's reported standard deviation also uses `ddof=1`.

### Output files

| File | Meaning |
|---|---|
| `outputs/results/dataset_summary.csv` | Counts by data variant. |
| `outputs/results/feature_importance.csv` | Diagnostic all-30 feature ranking for A/B/C. |
| `outputs/results/seed_8888_metrics.csv` | Full precision metrics and confusion counts for the main runs and Run A all-30 baselines. |
| `outputs/results/paper_comparison.csv` | Paper-reported ensemble metrics versus Run C seed 8888. |
| `outputs/results/repeat_metrics.csv` | Ten individual repeat-seed results. |
| `outputs/results/repeat_summary.csv` | Repeat mean and standard deviation. |
| `outputs/results/cross_validation_summary.csv` | Five-fold CV mean, sample SD, and fold count. |
| `outputs/results/paper_table_*.csv` | Paper-style presentation tables produced by `make_paper_tables.py`. |
| `outputs/figures/feature_importance.png` | Main Run C importance plot. |
| `outputs/figures/paper_size_confusion_matrix.png` | Run C ensemble confusion matrix. |
| `outputs/figures/paper_fig*.png` | Paper-style class distribution, importance, and accuracy figures, clearly captioned as our results. |

CSV files under `outputs/` are generated artifacts and can change when code, package versions, or input data change. Keep the seed/configuration and record versions when presenting new results.

**Roman Urdu:** Yeh hamare actual generated outputs hain; paper ke numbers nahi. Seed 8888 par hamari ensemble accuracy 91.52% hai, paper ki 95.4% se kam. Repeats aur CV extra checks hain, paper ke asal reported result ka replacement nahi.

---

## 10. Comparison, deviations, contribution, and limitations

### Paper versus implementation

| Topic | Research paper | Current project | Consequence / honest interpretation |
|---|---|---|---|
| Input records | Says 5,126; source selection is not explained. | A=11,055; B=5,849 unique; C=seeded 5,126 sample from B. | Same count for C, not verified same records. |
| Data ID | Paper prose mentions an ID field. | The checked-in ARFF has no ID; loader drops one if present. | No ID is used as a model feature. |
| Nine features | Random-forest-regressor selection; names listed in paper. | The names are hard-coded/configured from paper; RF-regressor importance is diagnostic only. | Reproduces feature set by name, not exact original feature-selection training process. |
| Feature selection order | Describes feature selection before prediction split. | Diagnostic importance is fitted on all records; model columns are fixed paper names. | Potential leakage in importance analysis; fixed chosen names are not learned from held-out labels. |
| Split | Seed 8888, 80/20. Stratification not established by paper details. | `train_test_split(test_size=0.2, random_state=8888)` without `stratify`. | Reproducible split, but random class proportions can vary. |
| Algorithms in ensemble | Seven listed models. | Same seven sklearn model families, hard voting. | Broadly aligned; software defaults may differ from paper's unknown implementation. |
| Hyperparameters | Not adequately reported. | sklearn defaults, except `max_iter=1000` for LR/MLP and seeds where available. | Exact score reproduction cannot be expected. |
| Experiment A | Microsoft Azure ML Studio; 30 features and 5,126 records. | sklearn individual baselines on 30 columns from Run A's 11,055 full rows, and only the seven configured model families. | Both compare individual models, but the platform, algorithms, and sample size differ; not a like-for-like reproduction. |
| Azure baselines | Includes averaged perceptron, Bayes point machine, decision jungle, locally deep SVM, and others. | No Perceptron/Bayes point machine/decision jungle/locally deep SVM implementation. | These Azure rows remain paper references, not reproduced models. |
| URL feature scraping | Paper describes extracting nine attributes from a submitted URL. | No URL extraction/scraper or prediction service. | Project starts from precomputed feature rows. |
| Model deployment | Paper describes printing a prediction. | No saved estimator, endpoint, web app, or browser extension. | This is an offline experiment pipeline. |
| Evaluation | Paper reports one test result and Azure model table. | Adds repeats and 5-fold CV. | Useful stability checks, but extra results are not paper results. |
| Paper scores | Ensemble 0.954/0.935/0.959/0.947. | Run C seed 8888: 0.9152/0.9136/0.9154/0.9145. | Our implementation does not match the reported scores. |
| Class ratio | Figure caption says 55% phishing / 45% legitimate. | Original data has 44.3% phishing / 55.7% legitimate. | The paper figure caption appears reversed relative to UCI counts. |
| Confusion labels | Printed order/count labels conflict with its metric arithmetic. | Positive=phishing; scikit confusion matrix is `[ [TN,FP], [FN,TP] ]`. | We explain the ambiguity and verify the Table IV arithmetic in a test. |
| Library reproducibility | Paper does not supply package versions. | `requirements.txt` names libraries but does not pin versions. | A fresh environment can produce slightly different numerical results. |

The detailed deviation register is also in [`deviations.md`](deviations.md).

**Roman Urdu:** Hamari implementation paper ke qareeb method follow karti hai lekin exact same nahi: paper ka asli 5,126-row sample aur hyperparameters maloom nahi, Azure ki jagah sklearn use hua, aur paper ka live URL feature scraping code mein maujood nahi. Yeh limitations chhupane ke bajaye saaf batani chahiye.

### What this project contributes

- A repeatable Python/sklearn experiment runner with settings centralized in YAML.
- Explicit validation of the ARFF schema and phishing-positive label convention.
- Three transparent row-count variants instead of pretending the paper's 5,126-row subset is known.
- Reproduced-by-name nine-feature model inputs and a separate importance diagnostic.
- Individual and ensemble metrics, full confusion counts, repeated seeds, and CV.
- A CSV comparison that exposes the gap from the paper rather than replacing it with a claimed match.
- Tests that check key dataset assumptions and the paper's confusion-matrix arithmetic.
- Paper-style tables/plots regenerated from our own saved outputs.

### Limitations to admit confidently

1. **Not a live detector:** no URL input, web scraping, HTML parser, DNS lookup, or browser extension.
2. **Unknown 5,126-row sample:** our C run is deterministic but not verified against the paper's exact subset.
3. **Not exact Azure reproduction:** Azure-specific learners and settings are unavailable in this code.
4. **Feature list is fixed:** the code does not dynamically select the current top nine.
5. **No hyperparameter search:** defaults are not necessarily optimal.
6. **No class-stratified 80/20 split:** the main split is random but not stratified.
7. **No scaling/imputation pipeline:** no scaling is applied. The available features are already small categorical numeric codes, but algorithm behaviour can still depend on encoding/scales.
8. **Potential dependence/leakage:** duplicate records can inflate apparent generalization in Run A; Run B/C address exact duplicates. The importance diagnostic uses all rows.
9. **One dataset/source:** no external-time, external-domain, or newer phishing validation.
10. **Not a calibrated risk score:** hard voting returns a class, not a trustworthy probability.
11. **Package versions are not pinned:** exact numerical reproducibility across environments is not guaranteed.
12. **No model persistence/API:** a later user cannot call a saved trained model without adding that capability.
13. **No strict statistical claim:** one seed and a handful of repeated splits do not prove significance or generalization to real traffic.
14. **Feature definitions are incomplete locally:** the feature-description DOCX is mentioned but absent; precise feature thresholds should be verified from the dataset documentation.
15. **Notebook path is machine-specific:** its launcher cell contains an absolute working-directory path and must be adjusted on another machine.

### Advantages and disadvantages

| Advantages | Disadvantages |
|---|---|
| Transparent, runnable scikit-learn code and YAML settings. | Approximate paper reproduction; unreported paper choices prevent exact matching. |
| Multiple algorithms show alternative decision patterns. | Hard vote can be worse than its strongest member; it is in our Run C. |
| Duplicate-free and paper-size variants expose sensitivity to row handling. | Random subsampling is not stratified and may alter class proportions. |
| Precision/recall/F1/confusion counts provide more than accuracy. | No URL feature extractor; current pipeline cannot classify an arbitrary URL. |
| Repeats and CV add evidence about split variability. | Results still depend on one dataset, implementation defaults, and package versions. |

### Sensible future improvements (not currently implemented)

1. Obtain and document the exact 5,126 records or state a defensible, reproducible sampling rule with source/hash.
2. Add a leakage-safe `Pipeline`/`ColumnTransformer` and select features only on training folds.
3. Compare two clearly labelled approaches: fixed paper feature names versus dynamically ranked top nine.
4. Run repeated stratified splits and nested cross-validation; report confidence intervals and variability.
5. Tune hyperparameters only within training folds, then keep a final untouched test set.
6. Add the missing Perceptron baseline if justified, but do not claim Azure model identity.
7. Pin package versions and record Python/OS/data hashes.
8. Evaluate calibration, precision-recall curves, and realistic false-negative/false-positive costs.
9. Build a separately tested feature extractor for URLs/HTML/DNS; this needs careful safety, privacy, and failure handling.
10. Save the trained pipeline and build a small API/UI only after validating the model on newer, independent data.

---

## 11. One-page oral defense

### A 30-second answer

> “We implemented an approximate reproduction of a 2019 phishing-website paper. We load the UCI ARFF dataset, map phishing to the positive class, compare full, unique, and seeded 5,126-row variants, and train seven scikit-learn models plus a hard-voting ensemble on the paper's nine named features. We also run individual 30-feature baselines, repeated seeds, and five-fold CV. Our Run C seed-8888 ensemble accuracy is 91.52%, below the paper's 95.4%; we report this difference honestly. The paper's exact sample and hyperparameters are unspecified, and our system does not scrape features from a live URL.”

### If an examiner says, “Why is your score lower?”

Say that exact matching is not supported by the available method description: the source of the paper's 5,126 records and its model hyperparameters are unknown; the paper used Azure for individual baselines; and a seeded sample from the 5,849 unique rows is only an approximation. Also distinguish the paper's experiment from our sklearn defaults. Do not invent a reason that has not been tested.

### If an examiner says, “Your ensemble is not the best model. Why use it?”

Agree. In Run C, Random Forest reaches 0.925 accuracy while the ensemble reaches 0.915. The paper studies majority voting and says it beats most individual comparisons, but it does not prove voting always wins. The practical lesson is to compare every model and choose based on validation data and error costs.

### If an examiner asks, “Where is the URL scanner?”

Answer that the present implementation begins at the structured feature matrix. The paper describes scraping features, but that extractor is outside the current repository scope. We would need to implement and validate it before claiming an end-to-end URL detector.

### If an examiner asks, “Does your code choose the top nine features?”

Answer no. It reads the nine names listed in the paper. It also calculates random-forest-regressor importance as a diagnostic and records the ranking. Those are two separate operations.

---

## 12. Challenging viva questions, detailed answers, and follow-ups

Try to answer before reading the answer. Follow-ups are likely examiner probes.

### A. Problem, research, and scope (Questions 1–10)

**1. What exact problem does this project solve?**  
**Answer:** It predicts whether a preprocessed website record is phishing or legitimate using the feature values in the UCI Phishing Websites dataset. It does not currently take a raw URL and collect those features itself.  
**Roman Urdu:** Yeh pehle se tayyar feature values se phishing ya legitimate ka faisla karta hai; raw URL se features khud nahi nikalta.  
**Follow-up:** What additional component is required to classify a newly typed URL?

**2. Why is phishing detection a classification problem?**  
**Answer:** Each record has a known discrete target category, phishing or legitimate. The model learns from labelled examples and predicts one of those classes for a new feature vector.  
**Roman Urdu:** Target do alag classes mein se ek hai; model labelled examples se seekh kar nayi row ko in mein se ek class deta hai.  
**Follow-up:** How would the problem change if the output were a continuous risk score?

**3. What is the project's main research question?**  
**Answer:** Whether a nine-feature, seven-classifier majority-vote approach can detect phishing records effectively, and how its result compares with the paper's report and individual classifiers. Our results show the comparison, not a guaranteed improvement.  
**Roman Urdu:** Hum dekhte hain ke 9 features aur 7 models ki voting kaisi perform karti hai; behtari pehle se guarantee nahi karte.  
**Follow-up:** What result would falsify the claim that the ensemble is better than each member?

**4. What was the motivation for using machine learning rather than manual URL inspection?**  
**Answer:** Phishing can imitate legitimate sites and use multiple structural and page signals. A learned model can combine several indicators consistently, while manual inspection is not scalable. This project evaluates structured records; it does not prove an operational deployment is safe.  
**Roman Urdu:** Manual checking har website ke liye mumkin nahi; model kai signals ko ek sath dekh sakta hai, lekin hamara experiment deployment ki safety prove nahi karta.  
**Follow-up:** What threats cannot be captured by this dataset?

**5. Define phishing in this project's context.**  
**Answer:** It is the positive class associated with ARFF `Result=-1`, converted in code to 1. The model learns the dataset's labels, not a legal or universal definition of phishing.  
**Roman Urdu:** Is project mein phishing label raw `-1` hai jo code mein `1` banta hai; model dataset ki labeling seekhta hai.  
**Follow-up:** Why is it important to define which class is positive?

**6. What is your implementation's actual contribution?**  
**Answer:** A reproducible sklearn pipeline, transparent data variants, explicit metrics and confusion counts, repeated/CV checks, paper comparison files, plots, and focused tests. We do not claim to invent a new learning algorithm or to exactly reproduce Azure.  
**Roman Urdu:** Hamari contribution reproducible pipeline, comparisons, metrics, extra validation aur tests hain; naya algorithm ya Azure ka exact clone nahi.  
**Follow-up:** Which component would you call the most useful engineering contribution?

**7. What is the difference between replication and reproduction here?**  
**Answer:** A strict replication would use the same records, split details, software, and settings. We cannot verify all those because the paper omits the exact 5,126-record sample and hyperparameters. Our work is therefore an approximate reproduction using documented choices.  
**Roman Urdu:** Exact same rows aur settings maloom nahi, is liye hamara kaam documented choices par approximate reproduction hai.  
**Follow-up:** What evidence would you need to call it an exact replication?

**8. Does the paper prove its ensemble is the best model?**  
**Answer:** No. Its Table II has individual models with accuracies above 0.954, including boosted decision tree at 0.973. Its claim is better understood as beating most listed comparisons, not every model.  
**Roman Urdu:** Nahi; paper ke kuch individual models ensemble se zyada accurate thay, is liye “har model se behtar” kehna ghalat hoga.  
**Follow-up:** Which table value is the strongest individual baseline in the paper?

**9. What is the difference between a paper result and our result?**  
**Answer:** A paper result is a value transcribed from the 2019 paper; an our-result value is calculated from this repository's actual predictions. They are kept in separate CSV columns so they cannot be confused.  
**Roman Urdu:** Paper result unki publication se copy kiya gaya hai; hamara result hamare code ki predictions se calculate hua hai.  
**Follow-up:** Which file has the direct numerical comparison?

**10. Why is the project not called a production phishing detector?**  
**Answer:** It has no feature scraper, external validation, persisted model, monitoring, API, or browser integration. It is an offline experimental classification pipeline.  
**Roman Urdu:** Is mein live URL scraper, deployed model, API ya browser integration nahi; yeh offline experiment hai.  
**Follow-up:** What tests would be mandatory before a production deployment?

### B. Dataset, features, and preprocessing (Questions 11–20)

**11. What file is the model trained on?**  
**Answer:** `data/Training Dataset.arff`, read using SciPy's `arff.loadarff`. The parsed result is represented as a pandas DataFrame.  
**Roman Urdu:** Model UCI ki ARFF file se train hota hai; SciPy usay parhta aur pandas table mein rakhta hai.  
**Follow-up:** Why use an ARFF parser instead of reading lines manually?

**12. How many records and predictor columns does the file contain?**  
**Answer:** It has 11,055 records and 30 predictors, plus `Result`. The checked-in file has no ID column. These assumptions are checked by tests.  
**Roman Urdu:** File mein 11,055 rows, 30 input features aur `Result` label hai; is copy mein ID column nahi.  
**Follow-up:** How many unique complete rows are in the file?

**13. What do the raw target values mean in this code?**  
**Answer:** The code's documented UCI orientation maps -1 to phishing/1 and +1 to legitimate/0. That mapping is explicit in `load_dataset`.  
**Roman Urdu:** Raw `-1` phishing class `1` banta hai aur raw `+1` legitimate class `0` banta hai.  
**Follow-up:** What would happen if the target labels changed to strings?

**14. Why use phishing as the positive class?**  
**Answer:** It makes recall directly answer “what proportion of phishing sites did we catch?” It also reconciles the paper's reported metrics with the confusion counts when TP=419 and TN=560.  
**Roman Urdu:** Is se recall seedha batata hai ke asal phishing mein se kitni pakri; yeh paper ke metrics se bhi match karta hai.  
**Follow-up:** How would precision/recall meaning change if legitimate were positive?

**15. Why does the loader decode byte strings?**  
**Answer:** ARFF libraries can return nominal/string fields as bytes. Decoding them to text before numeric conversion is a robust way to handle that representation.  
**Roman Urdu:** ARFF reader kuch values bytes mein de sakta hai; numeric conversion se pehle code un bytes ko text banata hai.  
**Follow-up:** What exception/value does the loader produce for a nonnumeric predictor?

**16. Does the preprocessing scale or normalize features?**  
**Answer:** No. The code converts columns to numeric and validates missing values, but applies no scaling. The dataset uses compact categorical numeric codes; still, scale-sensitive algorithms should be tested with preprocessing variants.  
**Roman Urdu:** Nahi, code scale normalize nahi karta; kuch algorithms ke liye future mein is ka asar alag se test karna chahiye.  
**Follow-up:** Which of the seven algorithms may be sensitive to feature scales?

**17. Does the code impute missing values?**  
**Answer:** No. It explicitly raises an error if predictor or target values are missing. That is preferable to silently fabricating values, but a future version could add a documented training-only imputer if the data required one.  
**Roman Urdu:** Missing values fill nahi hote; data mein missing value aaye to code error deta hai, chupke se guess nahi karta.  
**Follow-up:** Why must imputation be fitted only on training data?

**18. Why remove duplicate rows in Run B and C?**  
**Answer:** Exact repeated records can appear on both sides of a random split and make test performance look better than generalization to new records. Run B/C let us inspect performance after exact duplicate removal.  
**Roman Urdu:** Duplicate row train aur test dono mein aa kar score ko be-wajah barha sakti hai; B/C is asar ko check karte hain.  
**Follow-up:** Does exact duplicate removal solve all leakage or data-quality problems?

**19. What is the difference among Runs A, B, and C?**  
**Answer:** A uses all 11,055 rows; B removes duplicates and leaves 5,849; C takes a seeded 5,126-row sample from B. Only C is designed to approximate the paper's record count.  
**Roman Urdu:** A full data hai, B unique rows hain, aur C un unique rows se seed ke sath 5,126 ka sample hai.  
**Follow-up:** Why can we not say C is the paper's original data?

**20. How should you explain the 30 feature names if asked?**  
**Answer:** Group them by URL structure, domain/security/reputation, and page/HTML behaviour. Examples include `URL_Length`, `having_IP_Address`, `SSLfinal_State`, `URL_of_Anchor`, `SFH`, and `web_traffic`; precise dataset thresholds are not included locally.  
**Roman Urdu:** Features ko URL structure, domain/security/reputation aur page/HTML behavior ke groups mein samjhao; exact thresholds local files mein nahi.  
**Follow-up:** Which nine of the 30 are used in the main model?

### C. Features, leakage, and experiment design (Questions 21–30)

**21. List the nine features used by the classifiers.**  
**Answer:** `URL_of_Anchor`, `SSLfinal_State`, `Prefix_Suffix`, `web_traffic`, `having_Sub_Domain`, `age_of_domain`, `Request_URL`, `Page_Rank`, and `Links_in_tags`. They are configured from the paper's named list.  
**Roman Urdu:** Yehi paper ke naam diye gaye nau features hamare classifier ko diye jate hain.  
**Follow-up:** Are those exactly the current data's top nine feature importances?

**22. Does this implementation dynamically select the top nine features?**  
**Answer:** No. `get_paper_features` validates and returns the nine configured names. The random-forest-regressor ranking is stored as a separate diagnostic and does not decide which columns the classifiers receive.  
**Roman Urdu:** Nahi, classifier ke features config mein fixed hain; importance ranking unka selection nahi karti.  
**Follow-up:** How would you implement dynamic selection without leakage?

**23. Why compute random-forest-regressor importance if the feature list is fixed?**  
**Answer:** It documents how feature relevance ranks on our variants and supports a comparison plot. It also makes clear whether the paper's selected columns rank highly in our data, while keeping the paper's list stable.  
**Roman Urdu:** Ranking analysis aur plot ke liye hai; is se paper ki fixed list ko current data ke liye badla nahi jata.  
**Follow-up:** What is one weakness of impurity-based importance?

**24. What does feature importance mean here?**  
**Answer:** It is the fitted RandomForestRegressor's impurity-based relative importance for each input column in that variant. It is not a causal effect, a p-value, or proof that a feature improves held-out performance.  
**Roman Urdu:** Yeh model ke split-based importance ka score hai; causation ya test par faide ka saboot nahi.  
**Follow-up:** How could you test whether removing a feature actually harms generalization?

**25. Is there any leakage risk?**  
**Answer:** The diagnostic ranking is calculated using each full variant before the split, so it has access to target labels for eventual test records. However, that ranking does not choose the model's columns; those names are fixed by the paper. A cleaner future analysis would calculate ranks inside training folds.  
**Roman Urdu:** Importance ranking test labels bhi dekh leti hai, lekin model ke nau inputs fixed hain; behtar tareeqa selection ko training folds mein karna hai.  
**Follow-up:** What is the difference between diagnostic leakage and feature-selection leakage?

**26. Is the train/test split stratified?**  
**Answer:** No. The code calls `train_test_split` with test size and random state, but no `stratify` argument. Class proportions in each split can therefore vary.  
**Roman Urdu:** Nahi, split mein stratification nahi; is liye har split mein classes ka ratio badal sakta hai.  
**Follow-up:** What change would make the split stratified?

**27. What does seed 8888 guarantee?**  
**Answer:** It makes the pseudorandom sampling/splitting and estimators that support `random_state` reproducible under the same data, library behaviour, and environment. It does not guarantee identical results across all library versions or hardware.  
**Roman Urdu:** Same data aur environment mein random choices repeat honge; har library version par same result ki guarantee nahi.  
**Follow-up:** Why is a random seed not a substitute for repeated evaluation?

**28. Why are there two uses of random seeds?**  
**Answer:** `subsample_seed` selects the Run C records, while `paper_seed` controls the main split and seeded estimators. Repeat seeds 0–9 are additional split experiments.  
**Roman Urdu:** Ek seed C ke records select karta hai, doosra main split/model ko; 0 se 9 extra repeat splits hain.  
**Follow-up:** If you change only the split seed, does the C dataset membership change?

**29. What is the difference between a validation set and a test set?**  
**Answer:** Validation data help choose model/settings; a test set should be held back for an unbiased final estimate. This code uses a test split for reported metrics and uses CV/repeated splits as extra checks, but it does not perform hyperparameter tuning.  
**Roman Urdu:** Validation tuning ke liye hota hai, test final fair check ke liye; hamara code hyperparameter tuning nahi karta.  
**Follow-up:** Why should you not tune repeatedly against the final test set?

**30. Why use both a test split and cross-validation?**  
**Answer:** The fixed seed split provides a paper-aligned point comparison; CV gives an additional view of performance variability across folds. They answer related but not identical questions and should be reported separately.  
**Roman Urdu:** Fixed split paper se comparison ke liye, aur CV mukhtalif folds mein stability dekhne ke liye hai.  
**Follow-up:** Which number should be used for the paper's direct comparison?

### D. Model algorithms (Questions 31–40)

**31. Explain Gaussian Naive Bayes.**  
**Answer:** It applies Bayes' rule and assumes predictors are conditionally independent given the class, with Gaussian distributions for each feature/class. It is fast, but its assumptions are questionable for related website signals and categorical encodings.  
**Roman Urdu:** Yeh Bayes rule aur features ki conditional independence maan kar kaam karta hai; tez hai magar yahan assumptions perfect nahi.  
**Follow-up:** Why can Naive Bayes still work when its independence assumption is imperfect?

**32. Explain SVM in simple terms.**  
**Answer:** SVM searches for a decision boundary with a large margin between classes. The current `SVC` default uses an RBF kernel, which can represent nonlinear boundaries.  
**Roman Urdu:** SVM dono classes ke darmiyan behtar margin wali boundary dhoondta hai; RBF kernel nonlinear patterns bhi pakar sakta hai.  
**Follow-up:** What do C and gamma control in an RBF SVM?

**33. Explain KNN.**  
**Answer:** KNN finds nearby training examples and predicts the most common label among the neighbours. In the inspected environment, the default is five neighbours with uniform voting and Euclidean distance.  
**Roman Urdu:** KNN qareebi paanch examples dekhta aur unki aksariyat wali class predict karta hai.  
**Follow-up:** Why is KNN prediction expensive as the training set grows?

**34. Explain Logistic Regression.**  
**Answer:** It takes a weighted sum of input features and maps it through a logistic function to estimate class probability; classification uses a decision threshold. Despite its name, it is commonly used for classification.  
**Roman Urdu:** Yeh features ka weighted sum logistic function se probability banata hai aur threshold par class decide karta hai.  
**Follow-up:** What limitation follows from a linear decision boundary?

**35. Explain an MLP.**  
**Answer:** A multilayer perceptron passes inputs through connected layers with nonlinear activation functions and learns weights by optimization. The inspected sklearn default has one hidden layer of 100 nodes and ReLU; our config sets `max_iter=1000`.  
**Roman Urdu:** MLP hidden layer aur nonlinear activation se patterns seekhta hai; 1000 iterations dena convergence ki guarantee nahi.  
**Follow-up:** Does `max_iter=1000` prove it converged?

**36. Explain Gradient Boosting.**  
**Answer:** It builds weak decision-tree learners sequentially, with later learners correcting residual errors from earlier ones. This can capture nonlinear patterns, but tuning and overfitting control matter.  
**Roman Urdu:** Boosting trees ko bari bari banata hai; agla tree pehle models ki ghaltiyan sudharne ki koshish karta hai.  
**Follow-up:** How is boosting different from bagging?

**37. Explain Random Forest.**  
**Answer:** It fits many decision trees with sample/feature randomness and aggregates their outputs. The inspected default uses 100 trees and square-root feature selection for classification.  
**Roman Urdu:** Random Forest mukhtalif samples/features par kai trees banata aur unke votes combine karta hai.  
**Follow-up:** How does feature randomness decorrelate trees?

**38. Why include multiple kinds of algorithms?**  
**Answer:** They have different assumptions and decision boundaries, so they offer a meaningful comparison and may make complementary errors. Diversity is helpful to voting only if the models' errors are not too correlated.  
**Roman Urdu:** Mukhtalif algorithms mukhtalif ghaltiyan kar sakte hain; voting tab faida deti hai jab errors bohat zyada same na hon.  
**Follow-up:** How would you measure error diversity?

**39. Which sklearn parameters did the project explicitly choose?**  
**Answer:** It sets LR and MLP `max_iter=1000`, and passes a configured random state to estimators exposing that parameter. Most other settings are library defaults.  
**Roman Urdu:** LR aur MLP ke max iterations 1000 hain; supported models ko seed milta hai, baqi values defaults hain.  
**Follow-up:** Why can different sklearn versions change a default?

**40. Were the models hyperparameter-tuned?**  
**Answer:** No. The paper does not report its settings; our project uses defaults except the explicit iteration limits and seeds. We should not call these “optimal” parameters.  
**Roman Urdu:** Nahi, tuning nahi hui; default parameters ko optimal kehna theek nahi hoga.  
**Follow-up:** How would you tune them without biasing the final test estimate?

### E. Ensemble and code design (Questions 41–50)

**41. What is majority voting?**  
**Answer:** Each of the seven classifiers contributes one class prediction. The class with the most votes becomes the ensemble output.  
**Roman Urdu:** Saat models apni class vote dete hain; jis class ke votes zyada hon woh final prediction hoti hai.  
**Follow-up:** Is this hard voting or soft voting in our code?

**42. Why can seven binary votes not tie?**  
**Answer:** Seven is odd, so two classes cannot each receive exactly half of the votes. The smallest strict majority is four.  
**Roman Urdu:** Saat odd number hai, is liye tie nahi; kam az kam chaar votes se majority banti hai.  
**Follow-up:** Could a tie occur with an even number of models?

**43. What does `VotingClassifier(voting="hard")` do?**  
**Answer:** It clones/fits its component estimators and selects the class with the largest count of predicted labels. It does not average probabilities.  
**Roman Urdu:** Hard voting class labels ginti hai, probabilities ka average nahi nikalti.  
**Follow-up:** What additional capability is required for soft voting?

**44. Does the ensemble always improve accuracy?**  
**Answer:** No. It can reduce variance when errors are complementary, but correlated or weak members can hurt. In our Run C, Random Forest's 0.925 accuracy exceeds the ensemble's 0.915.  
**Roman Urdu:** Nahi, Run C mein Random Forest ensemble se zyada accurate tha; voting hamesha faida nahi deti.  
**Follow-up:** What model would you select if accuracy alone were the objective on that run?

**45. Why use Python?**  
**Answer:** Python supports readable data-science code and has a mature ecosystem for ARFF parsing, tabular data, machine learning, metrics, and plotting.  
**Roman Urdu:** Python mein data aur ML ke libraries bohat hain aur experiment code parhna/maintain karna asaan hai.  
**Follow-up:** Which parts are standard-library features rather than third-party libraries?

**46. Why use scikit-learn?**  
**Answer:** It provides consistent estimator APIs (`fit`, `predict`), model classes, voting, splitting, cross-validation, and metrics. It allows a small, testable implementation rather than custom algorithm code.  
**Roman Urdu:** Scikit-learn mein models, voting, splitting aur metrics aik jaisi APIs se milte hain; algorithms khud se likhne ki zarurat nahi.  
**Follow-up:** What does `fit` do compared with `predict`?

**47. Why use pandas?**  
**Answer:** It provides named columns and convenient DataFrame operations for selecting features, removing duplicates, and reading/writing CSV tables.  
**Roman Urdu:** Pandas named columns se features choose karna, duplicates hataana aur CSV parhna/likhna asaan banata hai.  
**Follow-up:** Why are explicit feature names safer than relying on numeric column positions?

**48. Why use SciPy?**  
**Answer:** `scipy.io.arff.loadarff` reads the dataset's ARFF format directly. This preserves the dataset structure without an ad hoc parser.  
**Roman Urdu:** SciPy ka ARFF reader dataset ko sahi structure mein load karta hai, manually parse karne ki zarurat nahi.  
**Follow-up:** What is ARFF?

**49. Why use YAML?**  
**Answer:** It puts experiment settings such as sample size, seed, columns, and model parameters in one human-readable configuration file. This reduces hidden constants in code.  
**Roman Urdu:** YAML mein seed, sample size aur models ki settings aik jagah clear likhi hoti hain.  
**Follow-up:** What validation does the code perform on configuration?

**50. Why use Matplotlib with the `Agg` backend?**  
**Answer:** The scripts save image files and need not open interactive windows. `Agg` allows headless execution in terminals, CI, or servers.  
**Roman Urdu:** Agg backend terminal ya server par window khole baghair PNG figures save karta hai.  
**Follow-up:** Which plotting script creates the paper-style figures?

### F. Metrics and interpretation (Questions 51–60)

**51. What is accuracy?**  
**Answer:** The fraction of all predictions that are correct: `(TP+TN)/(TP+TN+FP+FN)`. It treats both classes' errors equally and can hide poor minority-class performance.  
**Roman Urdu:** Accuracy total predictions mein sahi predictions ka hissa hai; class-wise ghaltiyan alag nahi dikhati.  
**Follow-up:** Give an example where a high accuracy is misleading.

**52. What is precision?**  
**Answer:** Of all records predicted phishing, the fraction truly phishing: `TP/(TP+FP)`. Higher precision means fewer legitimate sites are falsely flagged among alerts.  
**Roman Urdu:** Phishing predict kiye gaye records mein se asal phishing kitne hain, yeh precision batati hai.  
**Follow-up:** Which confusion count directly lowers precision?

**53. What is recall?**  
**Answer:** Of all actual phishing cases, the fraction caught: `TP/(TP+FN)`. Higher recall reduces missed phishing records.  
**Roman Urdu:** Asal phishing records mein se model ne kitne pakre, yeh recall hai.  
**Follow-up:** Which confusion count directly lowers recall?

**54. What is F1?**  
**Answer:** The harmonic mean of precision and recall. It penalizes a low value in either component more than a simple arithmetic average would.  
**Roman Urdu:** F1 precision aur recall ka harmonic mean hai; in mein se koi aik kam ho to F1 bhi neeche aata hai.  
**Follow-up:** Why not use F1 as the only metric?

**55. What does a false positive mean for this classifier?**  
**Answer:** A legitimate website is labelled phishing. In a real system this could block a valid site or create a warning, so it has a user cost.  
**Roman Urdu:** False positive mein safe website ko ghalti se phishing kaha jata hai, jis se user ko be-wajah warning mil sakti hai.  
**Follow-up:** How would a false-positive cost influence threshold selection?

**56. What does a false negative mean?**  
**Answer:** A phishing site is labelled legitimate. This can expose a user to a scam, so recall is especially important when missed attacks have high cost.  
**Roman Urdu:** False negative phishing site ko safe samajh leta hai, jo user ke liye khatarnak ho sakta hai.  
**Follow-up:** Would maximizing recall alone be enough?

**57. Read our Run C ensemble confusion matrix.**  
**Answer:** TN=474, FP=44, FN=43, TP=465. Among the 508 actual phishing records it caught 465; among 518 actual legitimate records it correctly cleared 474.  
**Roman Urdu:** 508 asal phishing mein se 465 pakre; 518 legitimate mein se 474 sahi clear huay.  
**Follow-up:** Calculate recall and precision from those counts.

**58. Why is Naive Bayes recall 1.0 but accuracy only 0.624 in Run C?**  
**Answer:** It caught all 508 phishing test examples, but predicted many legitimate examples as phishing: 386 false positives. A perfect recall value can coexist with poor precision/accuracy.  
**Roman Urdu:** Usne phishing miss nahi ki, magar 386 legitimate sites ko ghalti se phishing kaha; is liye accuracy kam hai.  
**Follow-up:** Which metric and count would you examine to understand that trade-off?

**59. Why is F1 called a harmonic mean?**  
**Answer:** It is `2PR/(P+R)`, which is pulled toward the smaller of precision and recall. This avoids an arithmetic mean making a very low component look less serious.  
**Roman Urdu:** Formula low precision ya recall ko zyada weight deta hai taa ke kamzor metric chhup na jaye.  
**Follow-up:** If precision is 1 and recall is 0, what is F1?

**60. How is the paper's confusion-table order different from sklearn's?**  
**Answer:** `confusion_matrix(labels=[0,1])` returns rows/columns in class order, conventionally `[[TN,FP],[FN,TP]]`. The paper-style formatting script displays columns TP, FN, FP, TN; do not confuse display order with matrix array order.  
**Roman Urdu:** Sklearn matrix ka order TN/FP/FN/TP hota hai; paper-style table columns TP/FN/FP/TN dikhati hain.  
**Follow-up:** Why do we explicitly pass labels `[0,1]`?

### G. Results, paper comparison, and statistics (Questions 61–70)

**61. What is our main Run C accuracy?**  
**Answer:** 0.9152047, or about 91.52%, for the majority-vote ensemble using seed 8888. The comparison CSV stores the full precision.  
**Roman Urdu:** Hamari Run C ensemble accuracy seed 8888 par 91.52% hai.  
**Follow-up:** What accuracy does the paper report?

**62. Did we match the paper's 95.4% accuracy?**  
**Answer:** No. Our seed-8888 Run C accuracy is 91.52%, about 3.88 percentage points lower. The guide and comparison CSV state that directly.  
**Roman Urdu:** Nahi, hamara score paper se taqreeban 3.88 percentage points kam hai.  
**Follow-up:** Name two missing paper details that could affect the result.

**63. Why is Run C not guaranteed to reproduce the paper's sample?**  
**Answer:** The paper says 5,126 records but does not document a selection rule or record IDs. We sample 5,126 from the 5,849 unique data rows with seed 8888. Matching count is not matching membership.  
**Roman Urdu:** Rows ke IDs ya selection rule paper mein nahi, is liye same row count ka matlab same records nahi.  
**Follow-up:** What data artifact would resolve this ambiguity?

**64. Which model has the highest Run C individual accuracy?**  
**Answer:** Random Forest at about 0.925, compared with ensemble 0.915. It is important to report this because the ensemble does not beat every individual classifier in this run.  
**Roman Urdu:** Run C mein Random Forest ki accuracy 92.5% hai jo ensemble se zyada hai.  
**Follow-up:** Why might voting reduce accuracy here?

**65. Which model has the best 30-feature Run A accuracy in our results?**  
**Answer:** Random Forest at about 0.973. The fact this equals the rounded paper boosted-tree score is coincidental; the models and experimental conditions differ.  
**Roman Urdu:** Hamare full-data 30-feature run mein Random Forest lagbhag 97.3% hai; paper ka boosted tree alag model aur setup tha.  
**Follow-up:** Why is it invalid to call those results a direct match?

**66. What does the repeated-seed mean show?**  
**Answer:** Across seeds 0–9 on the fixed Run C rows, ensemble mean accuracy is about 0.9314 with SD 0.0056. It gives a view of split variability, not the paper's fixed-seed number.  
**Roman Urdu:** Das split seeds ka average 93.14% aur standard deviation 0.56 percentage points hai; yeh paper ka seed-8888 score nahi.  
**Follow-up:** What does the standard deviation tell you?

**67. What does the five-fold CV result show?**  
**Answer:** Run C ensemble mean accuracy is about 0.9259 with sample SD 0.0110 across five stratified folds. It is an additional stability estimate, distinct from the fixed holdout.  
**Roman Urdu:** Paanch CV folds par average accuracy lagbhag 92.59% hai; isay fixed test score se alag report karte hain.  
**Follow-up:** Why is the CV mean not directly interchangeable with the held-out test score?

**68. Why is there a 1,026-row test set from 5,126 samples?**  
**Answer:** A 20% test fraction is 1,025.2; scikit-learn rounds the required test count up to 1,026. The remainder is 4,100 training records.  
**Roman Urdu:** 5126 ka 20% 1025.2 hota hai, scikit-learn isay 1026 test records tak round up karta hai.  
**Follow-up:** How does using `stratify=y` change the split goal?

**69. What does a negative difference in `paper_comparison.csv` mean?**  
**Answer:** The reproduction value minus the paper value is negative, so our measured metric is lower. For accuracy the difference is about -0.0388.  
**Roman Urdu:** Negative difference ka matlab hamara metric paper ke metric se kam hai.  
**Follow-up:** Why is this difference not necessarily proof that feature selection failed?

**70. Can you claim statistical significance from these results?**  
**Answer:** No. The project reports descriptive repeated-split/CV means and standard deviations, but does not run a preplanned significance test or compare matched records/seeds against the original.  
**Roman Urdu:** Nahi, sirf means aur standard deviations diye hain; formal significance test nahi hua.  
**Follow-up:** What design would support a stronger statistical comparison?

### H. Reproducibility, code, tests, and generated files (Questions 71–80)

**71. How do you run the experiment?**  
**Answer:** Activate the correct Conda environment, go to the repository root, and run `python -m src.run_all`. It writes results, plots, and a log.  
**Roman Urdu:** Conda environment activate karke project root se `python -m src.run_all` chalao.  
**Follow-up:** What command creates paper-style tables after that?

**72. Does `make_paper_tables.py` train models?**  
**Answer:** No. It reads `seed_8888_metrics.csv`, `dataset_summary.csv`, and `feature_importance.csv`, then writes presentation CSVs and PNGs. Run the experiment first.  
**Roman Urdu:** Nahi, yeh pehle se banay CSV parhta aur tables/figures banata hai; model train nahi karta.  
**Follow-up:** What error appears if its input CSV is missing?

**73. What does `PROJECT_ROOT` solve?**  
**Answer:** It derives the repository root from the source file's path, so paths to config/data/output do not depend on the terminal's current working directory in the same fragile way.  
**Roman Urdu:** `PROJECT_ROOT` source file se project ka root dhoondta hai taa ke data/output paths stable rahen.  
**Follow-up:** Why should users still run from the project root for module commands?

**74. Why use `logging` as well as `print`?**  
**Answer:** The log file records progress with timestamps for later inspection; `print` provides immediate completion locations to the terminal.  
**Roman Urdu:** Log baad mein run ki progress dikhata hai; print foran terminal par result folders batata hai.  
**Follow-up:** Where is the run log?

**75. What do the current tests cover?**  
**Answer:** They verify the 11,055×30 input shape and labels, variant row counts, paper feature names, and confusion-count arithmetic against reported metrics.  
**Roman Urdu:** Tests data shape/labels, A-B-C row counts, nau feature names aur paper metric arithmetic check karte hain.  
**Follow-up:** What important end-to-end behavior is not covered by these four tests?

**76. Why does the test use a hand-built confusion-vector example?**  
**Answer:** It checks the paper's printed Table III numbers against its Table IV metrics without claiming those counts came from our trained model.  
**Roman Urdu:** Yeh test paper ke counts aur metrics ka hisaab verify karta hai; yeh hamare model ke result nahi.  
**Follow-up:** Where are the real model's confusion counts stored?

**77. Are the model versions pinned?**  
**Answer:** No. `requirements.txt` lists package names without version constraints. A local environment inspection may show versions, but that alone does not make the repository environment reproducible.  
**Roman Urdu:** Nahi, requirements mein package versions lock nahi; doosre environment mein numbers badal sakte hain.  
**Follow-up:** What should a reproducibility manifest include?

**78. Why keep raw metric precision in CSV and round tables?**  
**Answer:** Full precision supports analysis and arithmetic checks; rounded tables are easier to read and match common paper presentation. `make_paper_tables.py` rounds only presentation table values.  
**Roman Urdu:** CSV mein exact decimals analysis ke liye rehte hain, jab ke report tables readability ke liye round hoti hain.  
**Follow-up:** Which file should be used for exact recalculation?

**79. What happens when the dataset file is missing?**  
**Answer:** The loader raises a `FileNotFoundError` with the expected path. It does not silently download data or produce fake output.  
**Roman Urdu:** Dataset na mile to code wazeh `FileNotFoundError` deta hai; khali ya fake result nahi banata.  
**Follow-up:** Why is an explicit failure better than a success-shaped empty result?

**80. What does a random state not control?**  
**Answer:** It does not pin library versions, floating-point implementation, data file contents, or every source of parallel nondeterminism. It controls the pseudorandom choices where the library accepts that seed.  
**Roman Urdu:** Seed package versions ya data file ko lock nahi karta; sirf supported random choices ko repeatable banata hai.  
**Follow-up:** How would you verify the input file has not changed?

### I. Critical thinking and research limitations (Questions 81–90)

**81. What is the biggest reproducibility gap in the original paper?**  
**Answer:** It does not identify which 5,126 rows were used, despite the available UCI file having 11,055 records. Its model hyperparameters are also absent.  
**Roman Urdu:** Paper ne 5126 records ka exact selection aur models ke hyperparameters nahi diye.  
**Follow-up:** Which gap makes exact data-level matching impossible?

**82. What is the biggest limitation of our current implementation?**  
**Answer:** It is not end-to-end from URL to prediction; it consumes fixed, precomputed features. Also, Run C does not reach the paper's reported metrics.  
**Roman Urdu:** System raw URL se features nahi nikalta aur Run C paper ke score tak nahi pohanchta.  
**Follow-up:** Which one would you address first for a practical product?

**83. Why should feature selection be inside each training fold?**  
**Answer:** Otherwise the selection algorithm can see labels from held-out records, which can bias estimated performance. Fitting selection only on training data better simulates unseen data.  
**Roman Urdu:** Selection sirf training fold par honi chahiye taa ke held-out labels se feature choice ko faida na ho.  
**Follow-up:** What sklearn design can enforce this sequence?

**84. Could duplicates inflate performance?**  
**Answer:** Yes. If identical or near-identical records appear in both train and test, the model may effectively see the answer during training. Run B/C remove exact duplicate rows, but not near-duplicates or source-level leakage.  
**Roman Urdu:** Haan, same ya milti-julti rows train aur test dono mein hon to score asli generalization se zyada ho sakta hai.  
**Follow-up:** How would you detect near-duplicate leakage?

**85. Why might a random sample change class composition?**  
**Answer:** The sample call does not stratify, so the resulting phishing/legitimate proportions can differ from the unique dataset. Run C has 2,647 phishing and 2,479 legitimate records.  
**Roman Urdu:** Sampling stratified nahi, is liye Run C mein phishing aur legitimate ka ratio original se badal sakta hai.  
**Follow-up:** Would stratification be more faithful or less faithful to the paper?

**86. Why is accuracy not sufficient for phishing detection?**  
**Answer:** It hides which class is missed and treats false alarms and missed attacks as equal. Precision, recall, F1, and the confusion counts show those trade-offs.  
**Roman Urdu:** Accuracy FP aur FN ka farq nahi dikhati; precision, recall aur confusion matrix ghaltiyon ko samjhate hain.  
**Follow-up:** Which error is more costly in a browser warning product?

**87. Does a high feature importance prove a feature causes phishing?**  
**Answer:** No. Importance measures how a fitted tree ensemble used a feature under its splitting criterion. It can reflect correlation, interactions, or bias and says nothing by itself about causation.  
**Roman Urdu:** Nahi, importance sirf batati hai model ne feature ko kaise use kiya; yeh causation ka saboot nahi.  
**Follow-up:** What study could evaluate causal claims?

**88. Does a 100% recall mean no phishing will ever be missed?**  
**Answer:** No. It means no phishing was missed on that particular test split by that model. New data can have different patterns; in this result the model also generated many false positives.  
**Roman Urdu:** 100% recall sirf us test split ke liye hai; naye data par miss ho sakta hai, aur FP bhi bohat thay.  
**Follow-up:** What would external temporal validation test?

**89. What is concept drift in this context?**  
**Answer:** The relationship between features and phishing labels can change as attackers adapt, websites change, or data collection changes. A model trained on old records can degrade.  
**Roman Urdu:** Attackers aur websites badalte rehte hain, is liye purane data par train model waqt ke sath kamzor ho sakta hai.  
**Follow-up:** How would you monitor drift safely?

**90. Is this model safe to automatically block websites?**  
**Answer:** The repository provides no calibrated probability, live validation, monitoring, or cost analysis, so automatic blocking is not justified by these experiments. At most, the work is a research baseline.  
**Roman Urdu:** Nahi, abhi automatic blocking ka dawa nahi kar sakte; model sirf research baseline hai.  
**Follow-up:** What human-in-the-loop design might reduce harm?

### J. Advanced extensions and final defense (Questions 91–100)

**91. How would you implement leakage-safe feature selection?**  
**Answer:** Put a selector and classifier into an sklearn `Pipeline`; during CV, each fold fits the selector only on its training partition. Keep a final untouched test set for one final estimate.  
**Roman Urdu:** Selector aur classifier ko sklearn Pipeline mein rakho taa ke har fold selector ko sirf training rows par fit kare.  
**Follow-up:** How would you preserve the paper's fixed-nine-feature comparison?

**92. How would you add scaling correctly?**  
**Answer:** Use a `Pipeline` with `StandardScaler` before scale-sensitive models such as SVM, KNN, Logistic Regression, and MLP, fit only on training data. Compare it against the current unscaled baseline.  
**Roman Urdu:** Scaler ko Pipeline mein rakh kar sirf training data par fit karo; phir scaled aur unscaled results compare karo.  
**Follow-up:** Should tree models necessarily receive the same scaler?

**93. How would you choose a decision threshold for a live system?**  
**Answer:** Use validation predictions and a stated business/security cost matrix to choose the threshold. Evaluate precision-recall and false-negative/false-positive trade-offs, then test once on held-out data.  
**Roman Urdu:** Validation par security aur false-alarm costs ke mutabiq threshold chuno, phir held-out test par aik martaba check karo.  
**Follow-up:** Why is the default 0.5 probability threshold not automatically optimal?

**94. How would you test if the ensemble adds value beyond Random Forest?**  
**Answer:** Use the same outer folds/splits for both models, compare paired per-fold or per-record outcomes, repeat with pre-registered metrics, and report uncertainty. Do not compare unrelated splits.  
**Roman Urdu:** Dono models ko same folds par compare karo taa ke farq model ka ho, alag split ka nahi.  
**Follow-up:** What does paired evaluation control for?

**95. How could you improve exact reproducibility?**  
**Answer:** Pin Python and package versions, checksum the dataset, publish row IDs for the 5,126 sample, centralize all parameters, and record the command and environment with the result artifacts.  
**Roman Urdu:** Python/packages pin karo, dataset checksum aur sample ke row IDs publish karo, aur run environment record karo.  
**Follow-up:** Which of these details is absent from the paper and therefore impossible for us to recover?

**96. What additional baseline would you add from the paper's Azure table?**  
**Answer:** A sklearn `Perceptron` could be added as an explicitly labelled analogue for Azure Averaged Perceptron. It would not be the same Azure implementation; compare its data split and metrics fairly.  
**Roman Urdu:** sklearn Perceptron ko approximate baseline bana sakte hain, magar usay Azure ka exact model nahi kehna.  
**Follow-up:** Why not label it simply “Azure Averaged Perceptron”?

**97. How would you build the missing URL feature extractor?**  
**Answer:** Define each feature's exact source and threshold from UCI documentation, implement extraction with timeouts and safe parsing, handle unavailable data explicitly, and test against known labelled examples. Keep it separate from classifier training.  
**Roman Urdu:** Pehle har feature ka rule verify karo, phir safe parser/timeout ke sath extractor likho aur labelled examples se test karo.  
**Follow-up:** Why is fetching arbitrary URLs from a server a security and privacy concern?

**98. What practical baseline might be simpler than a seven-model vote?**  
**Answer:** Compare a tuned Random Forest or Gradient Boosting model and a regularized Logistic Regression on identical folds. Our current Run C Random Forest already beats the vote on accuracy, so simplicity and validation should guide selection.  
**Roman Urdu:** Same folds par tuned Random Forest, Gradient Boosting aur Logistic Regression compare karo; zaroori nahi ke 7 models ki voting behtar ho.  
**Follow-up:** Which metric would you optimize if false negatives are most costly?

**99. What is the strongest honest conclusion from our current numbers?**  
**Answer:** The code executes a documented approximate reproduction, and the nine-feature hard-vote Run C reaches about 91.52% accuracy on the seed-8888 test split. This is below the paper's 95.4%; the current evidence does not establish that our ensemble is the best classifier.  
**Roman Urdu:** Hamari Run C accuracy 91.52% hai, paper ke 95.4% se kam; evidence ensemble ko best sabit nahi karta.  
**Follow-up:** What conclusion would be too strong?

**100. If you had 20 seconds to defend the project, what would you say?**  
**Answer:** “We implemented the paper's nine named features and seven-model majority vote in sklearn, with transparent data variants and reproducible evaluation. Our result is lower than the paper and we explain why exact reproduction is limited by its undocumented sample and hyperparameters. We also clearly identify that our code classifies pre-extracted feature records rather than scraping live URLs.”  
**Roman Urdu:** “Humne paper ke 9 named features aur 7-model voting sklearn mein banayi. Hamara score kam hai, kyun ke original sample/settings poori tarah maloom nahi, aur code live URL scrape nahi karta.”  
**Follow-up:** What is the first limitation you would address in future work?

---

## References and repository evidence

1. Ubing, A. A., Jasmi, S. K. B., Abdullah, A., Jhanjhi, N., and Supramaniam, M. (2019). *Phishing Website Detection: An Improved Accuracy through Feature Selection and Ensemble Learning*. IJACSA 10(1), 252–257. DOI: [10.14569/IJACSA.2019.0100133](https://doi.org/10.14569/IJACSA.2019.0100133). Local PDF: [paper file](../paper/Phishing_Website_Detection_An_Improved_Accuracy_th.pdf).
2. UCI Machine Learning Repository, Phishing Websites dataset (dataset 327). DOI: [10.24432/C51W2X](https://doi.org/10.24432/C51W2X).
3. Implementation: [`pipeline.py`](../src/pipeline.py), [`run_all.py`](../src/run_all.py), [`make_paper_tables.py`](../src/make_paper_tables.py), and [`config.yaml`](../config.yaml).
4. Experimental evidence: [`dataset_summary.csv`](../outputs/results/dataset_summary.csv), [`seed_8888_metrics.csv`](../outputs/results/seed_8888_metrics.csv), [`paper_comparison.csv`](../outputs/results/paper_comparison.csv), [`repeat_summary.csv`](../outputs/results/repeat_summary.csv), and [`cross_validation_summary.csv`](../outputs/results/cross_validation_summary.csv).

---

**Viva reminder:** If you do not know a precise feature threshold, Azure setting, or unavailable paper detail, say so. A clearly stated limitation is more defensible than a guessed answer.
