# Data

## Dataset
**UCI Phishing Websites** (dataset 327)
Link: https://archive.ics.uci.edu/dataset/327/phishing+websites  |  DOI: https://doi.org/10.24432/C51W2X

## Dataset file

`Training Dataset.arff` is included in this repository. If it is missing from
your checkout, download the UCI Phishing Websites dataset and place the file
here without renaming it.

## Additional reference file
| File | Use |
|---|---|
| `Phishing Websites Features.docx` | Feature descriptions (for the report) |

## Loading in Python
```python
import pandas as pd
from scipy.io import arff
data, meta = arff.loadarff("data/Training Dataset.arff")
df = pd.DataFrame(data).apply(lambda c: c.str.decode("utf-8")).astype(int)
print(df.shape, len(df.drop_duplicates()))   # we measured: 11055 rows, 5849 unique rows
```

## Notes
- We measured 11,055 rows and 5,849 unique rows. The paper says 5,126 records, so see `docs/deviations.md`.
- The pipeline maps the UCI target `-1` to phishing (positive class) and `+1` to legitimate.
- Drop an ID column if present. Public dataset: cite it, do not claim it as your own.
