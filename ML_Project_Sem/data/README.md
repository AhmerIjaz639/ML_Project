# Data

## Dataset
**UCI Phishing Websites** (dataset 327)
Link: https://archive.ics.uci.edu/dataset/327/phishing+websites

## Files to download from the UCI page
| File | Put here? | Use |
|---|---|---|
| `Training Dataset.arff` | Yes | Main data file used in this project |
| `Phishing Websites Features.docx` | Yes | Description of the 30 features (for the report) |
| `.old.arff` | Optional | Older version, not used |

## Steps
1. Open the dataset link above.
2. Go to the **Dataset Files** section and download the files in the table.
3. Place them in this `data/` folder. Do not rename `Training Dataset.arff`.

## Loading in Python
```python
import pandas as pd
from scipy.io import arff

data, meta = arff.loadarff("data/Training Dataset.arff")
df = pd.DataFrame(data)
df = df.apply(lambda c: c.str.decode("utf-8") if c.dtype == object else c).astype(int)
print(df.shape)
```

## Notes
- About 11,055 rows, 30 input features and one target column `Result`.
- Feature values are mostly -1, 0 and 1.
- Check the class balance and which label means "phishing" after loading, and state it in the report.
- If an `ID` column exists, drop it (it is not a real feature).
- The dataset is public; follow the UCI terms and cite it. Do not claim it as your own.
