# Source code

- `pipeline.py` loads and validates the ARFF data, creates the paper's three data
  variants, records random-forest-regressor feature importance, builds the seven
  scikit-learn classifiers, and calculates metrics.
- `run_all.py` runs the seed-8888 experiments, all-feature baselines, repeated
  splits, five-fold validation, paper comparison, and figures.

Run from the repository root with `python -m src.run_all`.
