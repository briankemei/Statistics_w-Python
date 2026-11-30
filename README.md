# Statistics with Python — Bike Sharing Capstone

## Research question

> **What drives bike-sharing demand, and how do those drivers differ between commuting (registered) and leisure (casual) riders across time of day, working status, season, and weather?**

**Hypotheses**

| Area | What we test | Hypothesis | Data |
|---|---|---|---|
| **Timing** | Hourly demand on working vs. non-working days, for each rider type | Registered demand has two peaks on working days (around 8am and 5pm). Casual demand has one peak in the early afternoon on both working and non-working days. | Hourly |
| **Composition** | The mix of casual and registered riders by day type and hour | Casual riders make up a much larger share on non-working days and in the middle of the day. | Hourly + daily |
| **Sensitivity** | How much temperature, humidity, weather condition, and season affect each group | Casual demand reacts more strongly to bad weather and cold. Registered demand at commute times on working days reacts least. | Daily (main) + hourly |
| **Robustness** | Whether the patterns hold in every season and in both 2011 and 2012 | The commuter/leisure pattern holds even though overall demand grew between the years. | Both |

**Definitions**
- *Rider type:* `casual` vs. `registered` counts.
- *Working status:* `workingday` (1 = weekday that isn't a holiday). Weekends and holidays count as non-working days.
- *Commute peak hours:* 7–9am and 4–7pm, fixed before analysis.
- *Weather:* `weathersit`, with "heavy rain/snow" merged into "light rain/snow" (only a handful of hours).

**Methods:** negative binomial regression, because the counts vary far more than a Poisson model allows. Effects are reported as percent changes in demand (incidence rate ratios). Hourly models group standard errors by day, because neighbouring hours are correlated.

**Out of scope:** forecasting and machine-learning models. Wind speed is reported as a data limitation rather than modelled (about 13% of its values are exactly zero).

**Notebook plan**
1. `01_eda.ipynb`: hourly demand curves, casual share, data checks
2. `02_timing_composition.ipynb`: timing and composition
3. `03_sensitivity.ipynb`: sensitivity to weather and season
4. `04_robustness.ipynb`: robustness checks and conclusions

## Data

Source: UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011–2012), hourly (`hour.csv`) and daily (`day.csv`).

## Dataset freeze
- `00_freeze.ipynb` cleans both raw files once and writes `data/clean.csv` (hourly) and `data/clean_day.csv` (daily). Those stay local.
- `freeze_receipt.json` records row counts, columns, and SHA-256 fingerprints of the raw and clean files.
- `data/sample_10k.csv` is a 10,000-row random sample (`random_state=42`) of the hourly clean file.

To reproduce: put `hour.csv` and `day.csv` next to the notebook and Run All.
