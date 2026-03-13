# IPL Match & Venue Analytics (Python)

This project performs structured analytics on IPL ball-by-ball data to understand team performance, toss strategy, venue dynamics, and extreme-score defense outcomes.

It includes a reproducible data-cleaning pipeline (team + venue standardisation) and analysis scripts/notebooks that generate insight tables and charts. Tableau dashboards are built separately using the cleaned outputs.

---

## Dataset
The dataset contains ball-by-ball IPL records with match metadata (date, venue, event), ball events (over/ball, extras, wickets), and match outcomes.  
Key strengths:
- Granular delivery-level records
- Supports match-level and venue-level aggregation
- Enables strategy analytics (toss, chase vs defend, high-score defense)

---

**Tableau is kept outside this repo** and uses the cleaned files from:
- `data/processed/matches_clean.csv`
- `data/processed/balls_clean.csv`

------------

## How to Run

1) Install dependencies
```bash
pip install -r requirements.txt

2) Place the raw dataset

Put IPL.csv in:

data/raw/IPL.csv

3) Run cleaning (File 3 pipeline)

This creates analysis-ready datasets with standardised teams/venues and consistent winner fields:

python scripts/file3_cleaning_pipeline.py

Outputs:

data/processed/matches_clean.csv

data/processed/balls_clean.csv

4) Run analysis (File 4)
python scripts/file4_analytics_extended.py

This prints summary tables and shows charts for:

Total runs by team

Toss impact and toss decision effectiveness

Venue chase vs defend win patterns

High-score defense (250+ first innings) overall and by venue

Average first innings score by venue

Score distribution buckets

Team-level defense success on 250+ matches

Home vs away win patterns (based on home venue mapping)


------
Notes / Assumptions

"Chase vs defend" is inferred using toss decision + match outcome (a standard approach when explicit batting-order fields are unavailable).

Home vs away analysis uses a configurable mapping of teams to canonical home venues. Neutral venues and venue changes across seasons may affect results.