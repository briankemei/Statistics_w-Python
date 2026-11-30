# Statistics with Python — Bike Sharing Capstone

## Research questions

**Overall aim:** What drives bike-sharing demand, and how do those drivers change across working status, time of day, season, weather, and rider type?

**Main research question:** Are casual and registered riders two different groups, leisure riders and commuters? How do their demand patterns across the day and between working and non-working days differ, and how do weather and season change those patterns?

**Sub-questions and hypotheses**

| | Question | Hypothesis | Data |
|---|---|---|---|
| **RQ1 Timing** | How does hourly demand change over the day on working vs. non-working days, for each rider type? | Registered demand has two peaks on working days (around 8am and 5pm). Casual demand has one peak in the early afternoon on both working and non-working days. | Hourly |
| **RQ2 Composition** | How much does the mix of casual and registered riders change between working and non-working days, and across hours? | Casual riders make up a much larger share on non-working days and in the middle of the day. | Hourly + daily |
| **RQ3 Sensitivity** | Do temperature, humidity, weather condition, and season affect the two groups by different amounts? | Casual demand reacts more strongly to bad weather and cold. Registered demand at commute times on working days reacts least. | Daily (main) + hourly |
| **RQ4 Robustness** | Do the same patterns show up in every season and in both 2011 and 2012? | The two-group pattern holds even though overall demand grew between the years. | Both |

**Definitions**
- *Rider type:* `casual` vs. `registered` counts.
- *Working status:* `workingday` (1 = weekday that isn't a holiday). Weekends and holidays count as non-working days.
- *Commute peak hours:* 7–9am and 4–7pm, fixed before analysis.
- *Weather:* `weathersit`, with "heavy rain/snow" merged into "light rain/snow" (only a handful of hours).

**Methods:** negative binomial regression, because the counts vary far more than a Poisson model allows. Effects are reported as percent changes in demand (incidence rate ratios). Hourly models group standard errors by day, because neighbouring hours are correlated.

**Out of scope:** forecasting and machine-learning models. Wind speed is reported as a data limitation rather than modelled (about 13% of its values are exactly zero).

**Notebook plan**
1. `01_eda.ipynb`: hourly demand curves, casual share, data checks
2. `02_timing_composition.ipynb`: RQ1, RQ2
3. `03_sensitivity.ipynb`: RQ3
4. `04_robustness.ipynb`: RQ4 and conclusions

## Data

Source: UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011–2012), hourly (`hour.csv`) and daily (`day.csv`).

## Dataset freeze
- `00_freeze.ipynb` cleans both raw files once and writes `data/clean.csv` (hourly) and `data/clean_day.csv` (daily). Those stay local.
- `freeze_receipt.json` records row counts, columns, and SHA-256 fingerprints of the raw and clean files.
- `data/sample_10k.csv` is a 10,000-row random sample (`random_state=42`) of the hourly clean file.

To reproduce: put `hour.csv` and `day.csv` next to the notebook and Run All.
