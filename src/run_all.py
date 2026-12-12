"""Run the paper-aligned phishing website detection experiments."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.pipeline import (
    PROJECT_ROOT,
    build_ensemble,
    build_models,
    calculate_metrics,
    feature_importance,
    get_paper_features,
    load_config,
    load_dataset,
    make_dataset_variants,
)


METRICS = ("accuracy", "precision", "recall", "f1")


def _fit_and_score(
    estimator,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    run: str,
    model_name: str,
    seed: int,
) -> dict:
    estimator.fit(x_train, y_train)
    prediction = estimator.predict(x_test)
    return calculate_metrics(
        y_test,
        prediction,
        run=run,
        model=model_name,
        seed=seed,
    ), prediction


def _split(features: pd.DataFrame, target: pd.Series, seed: int, test_size: float):
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=seed,
    )


def _write_feature_importances(
    variants: dict,
    config: dict,
    selected_features: list[str],
    output_path: Path,
) -> pd.DataFrame:
    rows = []
    for run_name, (features, target) in variants.items():
        importance = feature_importance(features, target, int(config["paper_seed"]))
        importance.insert(0, "run", run_name)
        importance["listed_in_paper"] = importance["feature"].isin(selected_features)
        importance["used_by_models"] = importance["listed_in_paper"]
        rows.append(importance)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(output_path, index=False)
    return result


def _save_confusion_matrix(row: dict, output_path: Path) -> None:
    matrix = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Legitimate", "Phishing"],
        yticklabels=["Legitimate", "Phishing"],
        xlabel="Predicted label",
        ylabel="True label",
        title="Paper-size run: majority-vote ensemble",
    )
    for row_index, values in enumerate(matrix):
        for column_index, value in enumerate(values):
            axis.text(column_index, row_index, str(value), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _save_importance_plot(importance: pd.DataFrame, selected: list[str], output_path: Path) -> None:
    run_name = "C_paper_size_subsample"
    run_importance = importance.loc[importance["run"] == run_name].head(15).sort_values("importance")
    colors = ["#2878B5" if feature in selected else "#B8C2CC" for feature in run_importance["feature"]]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(run_importance["feature"], run_importance["importance"], color=colors)
    axis.set(xlabel="Random-forest regressor importance", title="Feature importance (paper-size run)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _make_comparison(
    paper_metrics_path: Path,
    run_metrics: pd.DataFrame,
    run_name: str,
    seed: int,
    output_path: Path,
) -> pd.DataFrame:
    paper = pd.read_csv(paper_metrics_path)
    paper = paper.loc[
        (paper["item"] == "ensemble_7_models") & paper["metric"].isin(METRICS),
        ["metric", "value"],
    ].rename(columns={"value": "paper"})
    observed = run_metrics.loc[
        (run_metrics["run"] == run_name)
        & (run_metrics["model"] == "majority_vote")
        & (run_metrics["seed"] == seed),
        ["accuracy", "precision", "recall", "f1"],
    ]
    if len(observed) != 1:
        raise ValueError(f"Expected one paper-seed ensemble result for run '{run_name}'")
    observed = observed.melt(var_name="metric", value_name="reproduction")
    comparison = paper.merge(observed, on="metric", validate="one_to_one")
    comparison["difference"] = comparison["reproduction"] - comparison["paper"]
    comparison.to_csv(output_path, index=False)
    return comparison


def run() -> None:
    config = load_config()
    output_dir = PROJECT_ROOT / "outputs"
    results_dir = output_dir / "results"
    figures_dir = output_dir / "figures"
    logs_dir = output_dir / "logs"
    for directory in (results_dir, figures_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=logs_dir / "run_all.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    data_path = PROJECT_ROOT / config["data_path"]
    features, target = load_dataset(data_path, config["target_column"], config["id_column"])
    variants = make_dataset_variants(features, target, config)
    selected_features = get_paper_features(features, config)

    original_rows = len(features)
    unique_rows = len(pd.concat([features, target], axis=1).drop_duplicates())
    summary_rows = []
    for name, (variant_features, variant_target) in variants.items():
        options = config["runs"][name]
        summary_rows.append(
            {
                "run": name,
                "rows": len(variant_features),
                "features": variant_features.shape[1],
                "legitimate": int((variant_target == 0).sum()),
                "phishing": int((variant_target == 1).sum()),
                "duplicate_rows_removed": (
                    original_rows - unique_rows if options.get("drop_duplicates", False) else 0
                ),
                "subsampled_rows_removed": (
                    unique_rows - len(variant_features) if options.get("subsample", False) else 0
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(results_dir / "dataset_summary.csv", index=False)

    importance = _write_feature_importances(
        variants, config, selected_features, results_dir / "feature_importance.csv"
    )
    all_metrics = []
    paper_seed = int(config["paper_seed"])
    test_size = float(config["test_size"])

    for run_name, (variant_features, variant_target) in variants.items():
        x_train, x_test, y_train, y_test = _split(
            variant_features[selected_features], variant_target, paper_seed, test_size
        )
        for model_name, model in build_models(config, paper_seed).items():
            row, _ = _fit_and_score(
                model,
                x_train,
                y_train,
                x_test,
                y_test,
                run=run_name,
                model_name=model_name,
                seed=paper_seed,
            )
            all_metrics.append(row)
        ensemble_row, _ = _fit_and_score(
            build_ensemble(config, paper_seed),
            x_train,
            y_train,
            x_test,
            y_test,
            run=run_name,
            model_name="majority_vote",
            seed=paper_seed,
        )
        all_metrics.append(ensemble_row)
        logging.info("%s: majority-vote accuracy=%.4f", run_name, ensemble_row["accuracy"])

        if run_name == "C_paper_size_subsample":
            _save_confusion_matrix(
                ensemble_row, figures_dir / "paper_size_confusion_matrix.png"
            )

        if run_name == "A_full_data":
            full_x_train, full_x_test, full_y_train, full_y_test = _split(
                variant_features, variant_target, paper_seed, test_size
            )
            for model_name, model in build_models(config, paper_seed).items():
                row, _ = _fit_and_score(
                    model,
                    full_x_train,
                    full_y_train,
                    full_x_test,
                    full_y_test,
                    run="A_full_data_all_30_features",
                    model_name=model_name,
                    seed=paper_seed,
                )
                all_metrics.append(row)

    seed_metrics = pd.DataFrame(all_metrics)
    seed_metrics.to_csv(results_dir / "seed_8888_metrics.csv", index=False)

    paper_run = "C_paper_size_subsample"
    paper_features = variants[paper_run][0][selected_features]
    paper_target = variants[paper_run][1]
    repeated_rows = []
    for seed in config["repeat_seeds"]:
        seed = int(seed)
        x_train, x_test, y_train, y_test = _split(paper_features, paper_target, seed, test_size)
        row, _ = _fit_and_score(
            build_ensemble(config, seed),
            x_train,
            y_train,
            x_test,
            y_test,
            run=paper_run,
            model_name="majority_vote",
            seed=seed,
        )
        repeated_rows.append(row)
    repeated = pd.DataFrame(repeated_rows)
    repeated.to_csv(results_dir / "repeat_metrics.csv", index=False)
    repeated.groupby("model")[list(METRICS)].agg(["mean", "std"]).to_csv(
        results_dir / "repeat_summary.csv"
    )

    cross_validator = StratifiedKFold(
        n_splits=int(config["cv_folds"]), shuffle=True, random_state=paper_seed
    )
    cv_scores = cross_validate(
        build_ensemble(config, paper_seed),
        paper_features,
        paper_target,
        cv=cross_validator,
        scoring=list(METRICS),
        n_jobs=1,
        return_train_score=False,
    )
    cv_rows = [
        {
            "metric": metric,
            "mean": cv_scores[f"test_{metric}"].mean(),
            "std": cv_scores[f"test_{metric}"].std(ddof=1),
            "folds": int(config["cv_folds"]),
        }
        for metric in METRICS
    ]
    pd.DataFrame(cv_rows).to_csv(results_dir / "cross_validation_summary.csv", index=False)

    _make_comparison(
        PROJECT_ROOT / "paper" / "paper_reported_results.csv",
        seed_metrics,
        paper_run,
        paper_seed,
        results_dir / "paper_comparison.csv",
    )
    _save_importance_plot(
        importance, selected_features, figures_dir / "feature_importance.png"
    )
    logging.info("Completed reproduction pipeline; outputs written to %s", output_dir)
    print(f"Completed. Results: {results_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    run()
