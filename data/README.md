# Data

## Dataset
**UCI Phishing Websites** (dataset 327)
Link: https://archive.ics.uci.edu/dataset/327/phishing+websites  |  DOI: https://doi.org/10.24432/C51W2X

## Files to download
| File | Use |
|---|---|
| `Training Dataset.arff` | Main data file (put it in this folder, do not rename) |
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
- Check label counts yourself (phishing vs legitimate) and which value means phishing.
- Drop an ID column if present. Public dataset: cite it, do not claim it as your own.
