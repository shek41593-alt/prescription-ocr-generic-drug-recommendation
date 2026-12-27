import os
import pandas as pd
import json
from collections import Counter
import pprint

# Load manifest
manifest_path = r"e:\Trocr\data\processed\recognition\recognition_manifest.csv"
df = pd.read_csv(manifest_path)

print(df.columns.tolist())
print(df.head())
