"""Shared statistics for the bike-sharing capstone.

Only numpy, scipy and pandas. Every notebook imports from here, so the
negative binomial fit, the logistic fit and the week-block bootstrap are
written once and used the same way everywhere.

Every number that goes on a slide or in the report is saved with
`record(section, values)` into results.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special

SEED = 651
RESULTS = Path("results.json")
FIGURES = Path("figures")
SEASONS = {1: "winter", 2: "spring", 3: "summer", 4: "fall"}
COMMUTE_HOURS = [7, 8, 9, 16, 17, 18, 19]   # 7-9am and 4-7pm, fixed before analysis


# ----------------------------------------------------------------- data
def load(merge_heavy=True):
    """Read the frozen clean files. Heavy rain/snow (3 hours) is merged into light rain/snow."""
    hour = pd.read_csv("data/clean.csv", parse_dates=["timestamp", "dteday"])
    day = pd.read_csv("data/clean_day.csv", parse_dates=["dteday"])
    start = day["dteday"].min()
    for df in (hour, day):
        if merge_heavy:
            df["weathersit"] = df["weathersit"].clip(upper=3)
            df["weather_name"] = df["weathersit"].map({1: "clear", 2: "mist", 3: "light rain/snow"})
        df["week"] = (df["dteday"] - start).dt.days // 7   # the block for every bootstrap
    day["share"] = day["casual"] / day["cnt"]
    return hour, day


def design(df, season=True, year=True, temp_sq=True, hours=False):
    """Design matrix used by every regression.

    temp is centred at 20 C and measured in steps of 10 C; humidity is centred
    at 60% in steps of 10 points. Guards on clear weather, winter, 2011.
    """
    cols = {"const": np.ones(len(df)), "workingday": df["workingday"].to_numpy(float)}
    if season:
        for s in (2, 3, 4):
            cols[SEASONS[s]] = (df["season"] == s).to_numpy(float)
    if year:
        cols["yr"] = df["yr"].to_numpy(float)
    cols["mist"] = (df["weathersit"] == 2).to_numpy(float)
    cols["rain"] = (df["weathersit"] == 3).to_numpy(float)
    t = (df["temp_c"].to_numpy() - 20) / 10
    cols["temp"] = t
    if temp_sq:
        cols["temp_sq"] = t ** 2
    cols["hum"] = (df["hum_pct"].to_numpy() - 60) / 10
    if hours:   # hour of day, and its interaction with working day (commute peaks)
        hr, wd = df["hr"].to_numpy(), df["workingday"].to_numpy(float)
        for h in range(1, 24):
            cols[f"hr{h}"] = (hr == h).astype(float)
        for h in range(1, 24):
            cols[f"hr{h}_x_work"] = (hr == h) * wd
    return pd.DataFrame(cols, index=df.index)


def temp_multiplier(params, names, lo=5, hi=15):
    """Multiplier on the rate (or odds) going from lo to hi degrees C, with the squared term."""
    p = dict(zip(names, params))
    a, b = (lo - 20) / 10, (hi - 20) / 10
    return float(np.exp(p["temp"] * (b - a) + p.get("temp_sq", 0.0) * (b ** 2 - a ** 2)))


# ------------------------------------------------- negative binomial (NB2)
def nb_negll(theta, X, y):
    """Negative log-likelihood of NB2 with log link, and its gradient.

    theta = (beta..., log alpha). Var(y) = mu + alpha * mu^2.
    """
    beta, log_a = theta[:-1], theta[-1]
    a = np.exp(log_a)
    r = 1.0 / a
    eta = X @ beta
    mu = np.exp(eta)
    l1p = np.log1p(a * mu)
    ll = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
          - (r + y) * l1p + y * (log_a + eta))
    g_beta = X.T @ ((y - mu) / (1 + a * mu))
    dpsi = special.digamma(y + r) - special.digamma(r)
    g_a = np.sum((l1p - dpsi) / a ** 2 + (y - mu) / (a * (1 + a * mu)))
    return -ll.sum(), -np.append(g_beta, g_a * a)


def fit_nb(X, y, start=None):
    """Maximum-likelihood NB2 fit. Returns params (beta), alpha, log-likelihood."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if start is None:
        start = np.zeros(X.shape[1] + 1)
        start[0], start[-1] = np.log(y.mean()), np.log(0.1)
    res = optimize.minimize(nb_negll, start, args=(X, y), jac=True, method="L-BFGS-B",
                            options={"maxiter": 5000})
    if not res.success:
        raise RuntimeError(f"NB fit did not converge: {res.message}")
    return {"beta": res.x[:-1], "alpha": float(np.exp(res.x[-1])), "loglik": float(-res.fun),
            "theta": res.x, "k": X.shape[1] + 1}


def poisson_negll(beta, X, y):
    mu = np.exp(X @ beta)
    return -(y * (X @ beta) - mu - special.gammaln(y + 1)).sum(), -(X.T @ (y - mu))


def fit_poisson(X, y):
    """Maximum-likelihood Poisson fit, with the Pearson dispersion (1 if Poisson were right)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    b0 = np.zeros(X.shape[1]); b0[0] = np.log(y.mean())
    res = optimize.minimize(poisson_negll, b0, args=(X, y), jac=True, method="L-BFGS-B",
                            options={"maxiter": 5000})
    mu = np.exp(X @ res.x)
    disp = float(((y - mu) ** 2 / mu).sum() / (len(y) - X.shape[1]))
    return {"beta": res.x, "loglik": float(-res.fun), "k": X.shape[1], "dispersion": disp}


def nb_logpmf(y, mu, alpha):
    r = 1.0 / alpha
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def aic(fit):
    return 2 * fit["k"] - 2 * fit["loglik"]


# ------------------------------------------------------ logistic (binomial)
def fit_logit(X, k, n, start=None, tol=1e-9, maxit=100):
    """Binomial logistic regression for k successes out of n, by Newton's method.

    Also returns the Pearson dispersion phi and quasi-binomial standard errors
    (plain binomial SEs times sqrt(phi)).
    """
    X, k, n = np.asarray(X, float), np.asarray(k, float), np.asarray(n, float)
    beta = np.zeros(X.shape[1]) if start is None else start.copy()
    if start is None:
        beta[0] = special.logit(k.sum() / n.sum())
    for _ in range(maxit):
        p = special.expit(X @ beta)
        w = n * p * (1 - p)
        H = X.T @ (X * w[:, None])
        step = np.linalg.solve(H, X.T @ (k - n * p))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("logistic fit did not converge")
    p = special.expit(X @ beta)
    phi = float(((k - n * p) ** 2 / (n * p * (1 - p))).sum() / (len(k) - X.shape[1]))
    se_plain = np.sqrt(np.diag(np.linalg.inv(H)))
    return {"beta": beta, "phi": phi, "se_plain": se_plain, "se_quasi": se_plain * np.sqrt(phi)}


# ------------------------------------------------------ week-block bootstrap
def block_bootstrap(df, stat, B=1000, block="week", seed=SEED):
    """Resample whole weeks with replacement and recompute `stat(resampled_df)`.

    Days in the same week share weather spells, so resampling single days or
    hours would make every interval too narrow.
    """
    rng = np.random.default_rng(seed)
    groups = df.groupby(block).indices
    keys = np.array(list(groups))
    draws = []
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        draws.append(stat(df.iloc[np.concatenate([groups[g] for g in pick])]))
    return np.asarray(draws)


def ci(draws, level=0.95):
    lo, hi = np.percentile(draws, [50 * (1 - level), 50 * (1 + level)], axis=0)
    return lo, hi


# ------------------------------------------------------------- PCA (SVD)
def pca(X):
    """PCA by singular value decomposition of the centred matrix."""
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return {"scores": Xc @ Vt.T, "components": Vt, "explained": s ** 2 / (s ** 2).sum()}


# ------------------------------------------------------------- results
def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def record(section, values):
    """Save one notebook section's numbers into results.json (the deck and report copy from here)."""
    data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    data[section] = _clean(values)
    RESULTS.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return values


def pct(rate_ratio):
    """Rate ratio -> percent change."""
    return 100 * (np.asarray(rate_ratio) - 1)
