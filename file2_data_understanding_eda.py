# 02. DATA UNDERSTANDING & EDA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)

# --- Load dataset ---
df = pd.read_csv("IPL.csv", low_memory=False)

if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

print("Dataset shape:", df.shape)
df.head()

schema = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str),
    "non_null": df.notna().sum().values,
    "nulls": df.isna().sum().values,
    "null_%": (df.isna().mean() * 100).round(2).values,
    "nunique": df.nunique(dropna=True).values
}).sort_values("null_%", ascending=False)

schema.head(25)

top_missing = schema[schema["null_%"] > 0].head(25)

plt.figure(figsize=(10, 6))
plt.barh(top_missing["column"][::-1], top_missing["null_%"][::-1])
plt.xlabel("Missing Percentage")
plt.title("Top Columns by Missing Values")
plt.show()

cat_cols = df.select_dtypes(include=["object"]).columns

(df[cat_cols].nunique(dropna=True)
   .sort_values(ascending=False)
   .to_frame("unique_values")
   .head(25))

for c in ["batting_team", "bowling_team", "venue", "city",
          "extra_type", "wicket_kind", "event_name"]:
    if c in df.columns:
        print(f"\n{c}")
        print(df[c].value_counts(dropna=False).head(10))

num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols].describe().T

for c in ["runs_total", "runs_batter", "runs_extras", "over", "ball", "innings"]:
    if c in df.columns:
        df[c].hist(bins=50)
        plt.title(c)
        plt.show()

print("balls_per_over values:", df["balls_per_over"].dropna().unique())
print("over range:", df["over"].min(), df["over"].max())
print("ball range:", df["ball"].min(), df["ball"].max())
print("innings values:", sorted(df["innings"].dropna().unique()))

bad_runs = df[
    (df["runs_total"] < 0) |
    (df["runs_batter"] < 0) |
    (df["runs_extras"] < 0)
]
print("Negative run rows:", len(bad_runs))

mismatch = df[df["runs_total"] != (df["runs_batter"] + df["runs_extras"])]
print("Run mismatch rows:", len(mismatch))

match_cols = [
    "match_id", "date", "season", "match_type", "event_name",
    "venue", "city", "toss_winner", "toss_decision",
    "player_of_match", "match_won_by",
    "win_outcome", "result_type", "method", "superover_winner"
]
match_cols = [c for c in match_cols if c in df.columns]

matches_df = df[match_cols].drop_duplicates("match_id").copy()

print("Total matches:", matches_df["match_id"].nunique())
matches_df.head()

matches_df["season"].value_counts().head(10)
matches_df["venue"].value_counts().head(10)
(matches_df["toss_decision"].value_counts(normalize=True) * 100).round(1)

