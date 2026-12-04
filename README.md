# Statistics with Python — Bike Sharing Capstone

## Research question

> **Do commuters (registered riders) and leisure riders (casual riders) respond differently to working days and weather?**

Using Capital Bikeshare data from Washington D.C. (2011–2012), I compare how daily and hourly demand from each group is associated with day type, weather, temperature and season, holding the other factors fixed. *Respond* means *is associated with*: nothing here was randomized, so the project makes no causal claims.

Supporting questions cover **timing** (when each group rides), **composition** (the casual share by day type and hour) and **robustness** (whether the pattern holds in 2011 and 2012 and in every season).

## Plan: one question, step by step

| Step | Question | Method | Notebook |
|---|---|---|---|
| Explore | Does day type shape *when* registered riders ride, without being told? | PCA on each day's hourly profile | `01_eda` |
| Explore | Poisson or negative binomial for the counts? | Maximum likelihood, AIC | `01_eda` |
| One number | What share of rides is casual, and how sure are we? | MLE with Fisher SE, CLT, week-block bootstrap, Hoeffding | `02_timing_composition` |
| Bayesian | How sure are we of the 2012 casual share? Does a 2011 prior change it? | Beta prior → posterior | `02_timing_composition` |
| One test | Is the casual share higher on non-working days (subgroup `workingday`)? | Effect size with interval, permutation test, power, Benjamini–Hochberg across seasons | `02_timing_composition` |
| Model (baseline) | Does weather shift the *mix* of riders? | Logistic regression, 6 predictors, residual plot and VIF | `02_timing_composition` |
| Evaluation | Is the logistic model honest on unseen months, in each subgroup? | Month-held-out CV, log loss, calibration | `04_robustness` |
| **Model 1** | **Do working days, rain and temperature move casual demand more than registered?** | **Negative binomial regression** | `03_sensitivity` |
| Robustness | Does it hold by year and by season? Does weather help on held-out months? | Refits, log-linear check, hold-out | `04_robustness` |

## Hypotheses (set before the analysis)

| Area | Hypothesis |
|---|---|
| Timing | Registered demand has two peaks on working days (around 8am and 5pm). Casual demand has one early-afternoon peak. |
| Composition | Casual riders make up a much larger share on non-working days and in the middle of the day. |
| Sensitivity | Casual demand reacts more strongly to bad weather and cold. Working days push the two groups in opposite directions. |
| Robustness | The commuter/leisure pattern holds in both years and every season, even though demand grew between the years. |

## Definitions

- *Rider type:* `casual` vs. `registered` counts.
- *Working status:* `workingday` (1 = weekday that isn't a holiday). Weekends and holidays count as non-working days.
- *Commute hours:* 7–9am and 4–7pm, fixed before analysis.
- *Weather:* `weathersit`, with "heavy rain/snow" (3 hours) merged into "light rain/snow".
- *Temperature* enters with a squared term, because demand rises with warmth and then falls in the heat.

## Methods

- **Negative binomial regression** (Model 1) for daily casual and registered rides, fitted by maximum likelihood with my own code. Effects are rate ratios: the multiplier on expected daily rides. To test whether the groups *differ*, I compute the ratio of the two groups' rate ratios.
- **Logistic regression** (baseline model) for the casual share of each day's rides, with the same six predictors, checked by a residual plot, VIFs, month-held-out cross-validation and a calibration plot.
- **Week-block bootstrap** for every interval. Days in the same week share weather spells, so resampling single rides, hours or days would make intervals too narrow.
- **PCA** (standardized columns, and daily hourly shapes), a **permutation test** with power and Benjamini–Hochberg, a **paired t-test** for the commute peak, and a **Beta–binomial** Bayesian estimate with a named prior.
- A **log-linear model** (least squares on log rides) as a check on Model 1.

Dependencies: `pandas`, `numpy`, `scipy`, `matplotlib`. The regressions and the bootstrap are written in `capstone.py`; no `statsmodels` needed.

## Main results

All numbers come from `results.json`, written by the notebooks.

| Question | Result |
|---|---|
| PCA | Without the label, the first component puts **97.0%** of days (709 of 731) on the right side of working vs. non-working. Misses include Thanksgiving Fridays, Christmas week, Hurricane Sandy and D.C. Emancipation Day. |
| One number | Casual share of rides **0.1883** (95% CI 0.1785–0.1984, resampling weeks); Hoeffding guarantees ±0.0502 with 731 days. |
| One test | Mean daily casual share **0.2905** on non-working vs **0.1225** on working days: gap 0.168 (0.155–0.182), permutation p = 0.0001, significant in all four seasons after Benjamini–Hochberg. |
| Commute peak | On working days, registered rides at 8am are **2.94×** those at 1pm (95% CI 2.84–3.05). |
| Working day | Casual rides × **0.42** (−58%), registered × **1.33** (+33%). |
| Light rain/snow | Casual × **0.33** (−67%), registered × **0.51** (−49%). Casual drop is larger: ratio 0.65 (0.53–0.83). |
| 5 → 15 °C | Casual × **6.0**, registered × **2.0**. Ratio 3.0 (2.4–3.8). |
| Mist | Both fall a little; the groups do **not** clearly differ (ratio 0.95, 0.87–1.02). |
| Logistic model | Holding the others fixed, a working day multiplies the odds a ride is casual by **0.322** (0.305–0.338); rain or snow by 0.614 (0.481–0.751). |
| Evaluation | On held-out months, weather lowers log loss in both subgroups; calibration within 0.0217. |
| Robustness | Same directions in 2011 and 2012 and in every season; weather lowers log loss on held-out months for both groups. |

**Answer:** yes. Working days move the two groups in opposite directions, and rain and temperature are associated with much larger changes in casual demand than in registered demand.

## Notebooks

0. `00_freeze.ipynb`: clean both raw files once (see below)
1. `01_eda.ipynb`: data checks, hourly curves, overlapping columns, PCA, Poisson vs. negative binomial
2. `02_timing_composition.ipynb`: one number, Bayesian (MAP vs MLE), one test with power and BH, commute test, logistic baseline with diagnostics
3. `03_sensitivity.ipynb`: Model 1 (negative binomial), casual vs. registered with bootstrap intervals
4. `04_robustness.ipynb`: by year, by season, log-linear check, hold-out tests, calibration by subgroup, claims
5. `05_methods_check.ipynb`: eight course topics tested on this data (covariance and correlation, the multivariate normal, PCA, CLT and standard error, concentration inequalities, bootstrap and delta method, maximum likelihood, judging estimators), each with a verdict on what works here and what doesn't

Shared code: `capstone.py`. Numbers: `results.json`. Figures: `figures/`.

**Out of scope:** forecasting and machine-learning models. Wind speed is reported as a data limitation rather than modelled (about 13% of hours read exactly zero).

## Data

Source: UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011–2012), hourly (`hour.csv`) and daily (`day.csv`).

## Dataset freeze

- `00_freeze.ipynb` cleans both raw files once and writes `data/clean.csv` (hourly) and `data/clean_day.csv` (daily). Those stay local.
- `freeze_receipt.json` records row counts, columns, and SHA-256 fingerprints of the raw and clean files.
- `data/sample_10k.csv` is a 10,000-row random sample (`random_state=42`) of the hourly clean file.

To reproduce: put `hour.csv` and `day.csv` next to `00_freeze.ipynb` and Run All, then run notebooks 01–04 in order. Each one adds its section to `results.json`.
