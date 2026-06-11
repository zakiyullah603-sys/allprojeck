import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import matplotlib.pyplot as plt

df = pd.read_csv('/content/package_tourism (2).csv')
df.head()

df = pd.read_csv('/content/package_tourism (2).csv')
df.head()
https://docs.google.com/spreadsheets/d/1qDrgmFX7y8qpBNVGLheVEwWZjWCKyYzJt701LTRVtEw/edit#gid=0

print(df.info())
display(df.describe(include='all'))

for col in df.columns:
    print(f"Column '{col}': {df[col].nunique()} unique values, {df[col].isnull().sum()} null values")

print(f"The DataFrame 'df' has {df.shape[0]} rows and {df.shape[1]} columns.")

if df.shape[0] == 100:
    print("The dataset already has 100 entries.")
else:
    print(f"The dataset has {df.shape[0]} entries, which is not 100.")

    # Combine all 'Place_Tourism' columns into a single Series, dropping nulls
all_tourism_places = pd.concat([df['Place_Tourism1'],
                                df['Place_Tourism2'],
                                df['Place_Tourism3'],
                                df['Place_Tourism4'],
                                df['Place_Tourism5']]).dropna()

# Count the frequency of each unique tourism place
place_counts = all_tourism_places.value_counts()

# Display the top 10 most frequent tourism places
print("Top 10 Most Frequent Tourism Places:")
display(place_counts.head(10))

# Get the top 10 most frequent tourism places
top_10_places = place_counts.head(10)

plt.figure(figsize=(12, 7))
sns.barplot(x=top_10_places.values, y=top_10_places.index, palette='viridis')
plt.title('Top 10 Most Frequent Tourism Places')
plt.xlabel('Number of Mentions')
plt.ylabel('Tourism Place')
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='City', palette='viridis')
plt.title('Distribution of Packages by City')
plt.xlabel('City')
plt.ylabel('Number of Packages')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

 /tmp/ipykernel_1610/1959617601.py:5: FutureWarning: 

Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.

  sns.countplot(data=df, x='City', palette='viridis')
