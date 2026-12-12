# Outputs (evidence of execution)

Run `python -m src.run_all` from the repository root to generate:

- `results/seed_8888_metrics.csv`: individual classifiers, majority vote, and
  the all-30-feature Run A baselines.
- `results/paper_comparison.csv`: Run C metrics compared with the paper's
  reported ensemble metrics.
- `results/repeat_metrics.csv` and `results/repeat_summary.csv`: ten additional
  splits and their mean/standard deviation.
- `results/cross_validation_summary.csv`: five-fold stratified validation.
- `results/feature_importance.csv` and `results/dataset_summary.csv`: feature
  ranking and dataset variant details.
- `figures/`: feature-importance and confusion-matrix plots.
- `logs/run_all.log`: experiment progress.

Generated values are not copied from the paper; the comparison CSV keeps paper
metrics and reproduction metrics in separate columns.
