# Source code

- `pipeline.py` loads and validates the ARFF data, creates the paper's three data
  variants, records random-forest-regressor feature importance, builds the seven
  scikit-learn classifiers, and calculates metrics.
- `run_all.py` runs the seed-8888 experiments, all-feature baselines, repeated
  splits, five-fold validation, paper comparison, and figures.

Run from the repository root in an environment with the packages in
`requirements.txt` installed:

```bash
python -m src.run_all
```

For Conda, activate the intended environment before running the command. In
VS Code, select that same environment as the Python interpreter and (when using
`notebooks/file.ipynb`) as the notebook kernel.
