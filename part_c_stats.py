import json
import os

import numpy as np
import pandas as pd
from scipy import stats

os.makedirs("outputs", exist_ok=True)
CITIES4 = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    t["resolution_hours"] = pd.to_numeric(t["resolution_hours"].replace("", np.nan))
    return t[t["resolution_hours"].notna()].reset_index(drop=True)


def task1(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    desc = [("n", len(x)), ("mean", x.mean()), ("median", x.median()),
            ("std_sample", x.std(ddof=1)), ("std_population", x.std(ddof=0)),
            ("skew", x.skew()), ("q1", q1), ("q3", q3)]
    df_desc = pd.DataFrame(desc, columns=["metric", "value"]).round(4)
    df_desc["value"] = df_desc["value"].map(lambda v: int(v) if float(v).is_integer() else v)
    df_desc.to_csv("outputs/descriptives.csv", index=False)
    out = [("IQR", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    out.append(("zscore", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(out, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)


def task2(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)

    def row(method, s):
        share = s["city"].value_counts(normalize=True).reindex(pop_share.index).fillna(0)
        tvd = 0.5 * (share - pop_share).abs().sum()
        return (method, len(s), abs(s["resolution_hours"].mean() - pop_mean), tvd)

    srs = df.sample(400, random_state=7)
    strat = df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7)
    conv = df.sort_values(["city", "ticket_id"]).head(400)
    pd.DataFrame([row("srs", srs), row("stratified", strat), row("convenience", conv)],
                 columns=["method", "n", "mean_error", "city_tvd"]).round(4).to_csv(
        "outputs/sampling.csv", index=False)

    values = df["resolution_hours"].values
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    emp = means.std(ddof=1)
    th = values.std(ddof=0) / np.sqrt(50)
    clt = {"empirical_sd_of_means": round(float(emp), 4), "theoretical_se": round(float(th), 4),
           "ratio": round(float(emp / th), 4),
           "skew_of_means": round(float(pd.Series(means).skew()), 4),
           "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    json.dump(clt, open("outputs/clt.json", "w"), indent=2)


def task3(df):
    x = df["resolution_hours"].values
    rows = []
    # T1
    n = len(x)
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "mean resolution time = 24h (one-sample)", t1, n - 1, p1))
    # T2
    dow = pd.to_datetime(df["created_at"]).dt.dayofweek
    a, b = x[dow < 5], x[dow >= 5]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    d2 = len(a) + len(b) - 2
    rows.append(("T2", "weekday vs weekend mean resolution", t2, d2, 2 * stats.t.sf(abs(t2), d2)))
    # T3
    ag = pd.read_csv("data/agents.csv")
    diff = (ag["hours_before"] - ag["hours_after"]).values
    t3 = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
    rows.append(("T3", "paired agent hours before vs after training", t3, len(diff) - 1,
                 2 * stats.t.sf(abs(t3), len(diff) - 1)))
    # T4
    m = df[df["city"].isin(CITIES4)]
    groups = [m.loc[m["city"] == c, "resolution_hours"].values for c in CITIES4]
    k, N = len(groups), sum(len(g) for g in groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    f = (ssb / (k - 1)) / (ssw / (N - k))
    rows.append(("T4", "equal mean resolution across 4 metro cities (ANOVA)", f, k - 1,
                 stats.f.sf(f, k - 1, N - k)))
    # T5
    ct = pd.crosstab(m["city"], m["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(ct)
    rows.append(("T5", "channel mix independent of city (chi-square)", chi2, dof, p5))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["decision"] = np.where(out["p_value"] < 0.05, "reject_H0", "fail_to_reject_H0")
    out.to_csv("outputs/hypothesis_tests.csv", index=False)


def task4(df):
    m = df[df["city"].isin(CITIES4)]
    rows = []
    for c in CITIES4:
        g = m.loc[m["city"] == c, "resolution_hours"]
        n, mean, s = len(g), g.mean(), g.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, mean, mean - h, mean + h))
    pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).round(4).to_csv(
        "outputs/confidence_intervals.csv", index=False)

    values = df["resolution_hours"].values
    res = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)
        crit = stats.t.ppf(0.975, size - 1)
        rej = 0
        for _ in range(2000):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
            rej += abs(t) > crit
        res.append((true_mean, size, rej / 2000))
    pd.DataFrame(res, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        "outputs/error_rates.csv", index=False)


if __name__ == "__main__":
    df = load_closed()
    task1(df["resolution_hours"])
    task2(df)
    task3(df)
    task4(df)
    for f in ["descriptives.csv", "outliers.csv", "sampling.csv", "hypothesis_tests.csv",
              "confidence_intervals.csv", "error_rates.csv", "clt.json"]:
        print(f)
        print(open("outputs/" + f).read())