"""Rebuild the tables and figures of the paper from OUR result files.

This script does not train anything. It only reads the CSV files that
src/run_all.py already wrote to outputs/results and turns them into tables
and pictures that look like the ones in the paper:

    Table I   confusion counts of the individual models   (TP FN FP TN)
    Table II  metrics of the individual models
    Table III confusion counts of the proposed ensemble
    Table IV  metrics of the proposed ensemble
    Fig. 3    class distribution of the dataset
    Fig. 4    feature importance of all 30 features
    Fig. 5    accuracy of the models

Run it from the project root AFTER python -m src.run_all :

    python -m src.make_paper_tables

Important: the numbers are ours (scikit-learn), not the paper's Azure ML
numbers. Every picture says so in its title.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save pictures only, never open a window
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Run names exactly as written by run_all.py
RUN_BASELINE = "A_full_data_all_30_features"   # 7 models, all 30 features
RUN_PAPER_SIZE = "C_paper_size_subsample"      # 5,126 rows, 9 features

MODEL_NAMES = {
    "gaussian_nb": "Gaussian Naive Bayes",
    "svm": "SVM",
    "knn": "KNN",
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP Neural Network",
    "gradient_boosting": "Gradient Boosting",
    "random_forest": "Random Forest",
    "majority_vote": "Ensemble (majority vote)",
}


def _read(name: str) -> pd.DataFrame:
    """Read one result file and stop with a clear message if it is missing."""
    path = RESULTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run 'python -m src.run_all' first."
        )
    return pd.read_csv(path)


def _pick_run(metrics: pd.DataFrame, run: str) -> pd.DataFrame:
    """Rows of one run, with readable model names, in a fixed order."""
    rows = metrics.loc[metrics["run"] == run].copy()
    if rows.empty:
        raise ValueError(f"No rows for run '{run}' in seed_8888_metrics.csv")
    order = {name: index for index, name in enumerate(MODEL_NAMES)}
    rows["order"] = rows["model"].map(order)
    rows = rows.sort_values("order").drop(columns="order")
    rows["Classification"] = rows["model"].map(MODEL_NAMES)
    return rows.reset_index(drop=True)


def _confusion_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Paper layout: True Positive, False Negative, False Positive, True Negative."""
    table = rows[["Classification", "tp", "fn", "fp", "tn"]].copy()
    table.columns = [
        "Classification",
        "True Positive",
        "False Negative",
        "False Positive",
        "True Negative",
    ]
    return table


def _metric_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Paper layout: Accuracy, Precision, Recall, F1 Score (3 decimals)."""
    table = rows[["Classification", "accuracy", "precision", "recall", "f1"]].copy()
    table.columns = ["Classification", "Accuracy", "Precision", "Recall", "F1 Score"]
    for column in table.columns[1:]:
        table[column] = table[column].round(3)
    return table


def _save_table(table: pd.DataFrame, file_stem: str, title: str) -> None:
    """Save a table as CSV and also as a plain black and white picture."""
    table.to_csv(RESULTS_DIR / f"{file_stem}.csv", index=False)

    height = 0.45 * (len(table) + 2) + 0.6
    figure, axis = plt.subplots(figsize=(9, height))
    axis.axis("off")
    axis.set_title(title, fontsize=10, pad=8)
    drawn = axis.table(
        cellText=table.values.tolist(),
        colLabels=list(table.columns),
        cellLoc="center",
        loc="center",
    )
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(9)
    drawn.scale(1, 1.4)
    drawn.auto_set_column_width(list(range(len(table.columns))))
    for (row, _), cell in drawn.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_facecolor("white")
        if row == 0:
            cell.set_text_props(weight="bold")
    figure.savefig(FIGURES_DIR / f"{file_stem}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def _fig3_class_distribution(summary: pd.DataFrame) -> None:
    """Fig. 3: share of phishing and legitimate websites in each data version."""
    figure, axes = plt.subplots(1, len(summary), figsize=(3.2 * len(summary), 3.6), sharey=True)
    for axis, (_, row) in zip(axes, summary.iterrows()):
        total = row["phishing"] + row["legitimate"]
        shares = [row["phishing"] / total, row["legitimate"] / total]
        bars = axis.bar(["Phishing (1)", "Legitimate (0)"], shares, color=["black", "white"], edgecolor="black")
        for bar, value in zip(bars, shares):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.1%}", ha="center", fontsize=8)
        axis.set_title(f"{row['run']}\n{int(total):,} rows", fontsize=8)
        axis.set_ylim(0, 0.8)
        axis.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("Share of websites")
    figure.suptitle("Fig. 3 (our data): class distribution of the dataset", fontsize=10)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "paper_fig3_class_distribution.png", dpi=200)
    plt.close(figure)


def _fig4_importance(importance: pd.DataFrame) -> None:
    """Fig. 4: importance of ALL 30 features (paper's nine are black)."""
    data = importance.loc[importance["run"] == RUN_PAPER_SIZE].sort_values("importance")
    colors = ["black" if flag else "#c8c8c8" for flag in data["listed_in_paper"]]
    figure, axis = plt.subplots(figsize=(7, 8))
    axis.barh(data["feature"], data["importance"], color=colors)
    axis.set_xlabel("Relative importance")
    axis.set_title(
        "Fig. 4 (our run C): all 30 features ranked by importance\n"
        "black bars = the nine features chosen by the paper, grey = the other 21",
        fontsize=10,
    )
    axis.tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "paper_fig4_feature_importance_all30.png", dpi=200)
    plt.close(figure)


def _fig5_accuracy(baseline: pd.DataFrame, nine: pd.DataFrame) -> None:
    """Fig. 5: accuracy of each model, 30 features versus nine features."""
    names = [name for name in nine["Classification"]]
    base = baseline.set_index("Classification")["accuracy"]
    chosen = nine.set_index("Classification")["accuracy"]
    positions = range(len(names))
    width = 0.38

    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar([p - width / 2 for p in positions], [base.get(n, float("nan")) for n in names],
             width, label="All 30 features (run A)", color="white", edgecolor="black", hatch="//")
    axis.bar([p + width / 2 for p in positions], [chosen[n] for n in names],
             width, label="Nine features (run C)", color="black", edgecolor="black")
    axis.set_xticks(list(positions))
    axis.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.5, 1.0)
    axis.set_title("Fig. 5 (our scikit-learn results): accuracy of the models", fontsize=10)
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "paper_fig5_accuracy_models.png", dpi=200)
    plt.close(figure)


def run() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics = _read("seed_8888_metrics.csv")
    summary = _read("dataset_summary.csv")
    importance = _read("feature_importance.csv")

    baseline = _pick_run(metrics, RUN_BASELINE)      # 7 models, 30 features
    paper_run = _pick_run(metrics, RUN_PAPER_SIZE)   # 7 models + vote, 9 features
    ensemble = paper_run.loc[paper_run["model"] == "majority_vote"]
    singles = paper_run.loc[paper_run["model"] != "majority_vote"]

    # Table I and II: individual models on all 30 features (our version of Azure)
    _save_table(
        _confusion_table(baseline),
        "paper_table_I_confusion_all_features",
        "Table I (our results): confusion matrix of individual models, all 30 features, run A",
    )
    _save_table(
        _metric_table(baseline),
        "paper_table_II_metrics_all_features",
        "Table II (our results): metrics of individual models, all 30 features, run A",
    )

    # Same two tables for the nine selected features (run C, paper size)
    _save_table(
        _confusion_table(singles),
        "paper_table_I_confusion_nine_features",
        "Table I style (our results): individual models, nine features, run C",
    )
    _save_table(
        _metric_table(singles),
        "paper_table_II_metrics_nine_features",
        "Table II style (our results): individual models, nine features, run C",
    )

    # Table III and IV: the proposed ensemble
    _save_table(
        _confusion_table(ensemble),
        "paper_table_III_ensemble_confusion",
        "Table III (our results): confusion matrix of the proposed ensemble, run C",
    )
    _save_table(
        _metric_table(ensemble),
        "paper_table_IV_ensemble_metrics",
        "Table IV (our results): metrics of the proposed ensemble, run C",
    )

    # Figures
    _fig3_class_distribution(summary)
    _fig4_importance(importance)
    _fig5_accuracy(baseline, paper_run)

    print("Tables saved in:", RESULTS_DIR)
    print("Figures saved in:", FIGURES_DIR)


if __name__ == "__main__":
    run()