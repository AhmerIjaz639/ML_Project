import pandas as pd
from scipy.io import arff
data, _ = arff.loadarff("Training Dataset.arff")
df = pd.DataFrame(data).apply(lambda c: c.str.decode("utf-8")).astype(int)
print(len(df), len(df.drop_duplicates()))