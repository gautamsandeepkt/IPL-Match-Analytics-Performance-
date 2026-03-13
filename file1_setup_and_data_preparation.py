# ==============================
# 01. SETUP & DATA PREPARATION
# ==============================

# --- Core Libraries ---
import numpy as np
import pandas as pd
import warnings

# --- Visualization (basic config only) ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)

# --- Load the dataset ---
df = pd.read_csv("IPL.csv", low_memory=False)

# --- Initial Data Cleaning ---
# Drop unwanted index column if present
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Parse date safely
df["date"] = pd.to_datetime(df["date"], errors="coerce")

print("Ball-by-ball dataset shape:", df.shape)

# --- Create match-level base table ---
match_cols = [
    "match_id", "date", "season", "match_type", "event_name",
    "venue", "city", "team1", "team2",
    "toss_winner", "toss_decision",
    "winner", "result"
]
match_cols = [c for c in match_cols if c in df.columns]

matches_df = df[match_cols].drop_duplicates("match_id").copy()

print("Total unique matches:", matches_df["match_id"].nunique())
