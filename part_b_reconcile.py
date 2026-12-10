# Rounding note: SQLite rounds a half away from zero, pandas rounds a half to the even digit,
# so the two engines can differ by exactly 0.01 on an exact half (e.g. S1861 in q08: -15.63 vs -15.62).
# Numeric columns are therefore compared with abs(a - b) <= 0.01 + 1e-9.
import os
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def sql(con, name):
    text = open("queries.sql", encoding="utf-8").read()
    import re
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    q = dict(zip(parts[1::2], parts[2::2]))[name]
    return q.strip().rstrip(";")


def run_sql(con, name):
    return pd.read_sql_query(sql(con, name), con)


def same(a, b, keys=None):
    """Compare two DataFrames: same shape, same columns, numeric within TOL."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].astype(float).values, b[c].astype(float).values
            ok = (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= TOL)
            if not ok.all():
                return False
        else:
            if not (a[c].astype(str).values == b[c].astype(str).values).all():
                return False
    return True


def main():
    os.makedirs("outputs", exist_ok=True)
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    # the feature table Part D trains on is the q09 output
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    rows = []

    # q02
    g = subs.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                    avg_charges_inr=("monthly_charges_inr", "mean"),
                                    churn_rate_pct=("churned", "mean")).reset_index()
    g["churn_rate_pct"] *= 100
    g = g.merge(plans[["plan_id"]], on="plan_id").sort_values("plan_id")
    g[["avg_charges_inr", "churn_rate_pct"]] = g[["avg_charges_inr", "churn_rate_pct"]].round(2)
    s = run_sql(con, "q02_plan_summary")
    rows.append(("q02", "pandas", len(s), len(g), same(s, g)))

    # q03
    cnt = subs.groupby("plan_id").size()
    p = plans[["plan_id", "plan_name"]].copy()
    p["subscribers"] = p["plan_id"].map(cnt).fillna(0).astype(int)
    p = p.sort_values("plan_id")
    s = run_sql(con, "q03_plan_leftjoin")
    rows.append(("q03", "pandas", len(s), len(p), same(s, p)))

    # q05
    bill = set(tickets.loc[tickets.category == "billing", "subscriber_id"])
    rout = set(tickets.loc[tickets.category == "router", "subscriber_id"])
    # UNION ALL of two DISTINCT sides = sum of the two set sizes
    o = pd.DataFrame([{"n_union_all": len(bill) + len(rout), "n_union": len(bill | rout),
                       "n_intersect": len(bill & rout), "n_billing_only": len(bill - rout)}])
    s = run_sql(con, "q05_set_operations")
    rows.append(("q05", "pandas", len(s), len(o), same(s, o)))

    # q07 (pandas)
    t0 = time.perf_counter()
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    d = d.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = d.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = d.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = d.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    q07_pd = d[d.row_num <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    t_pd7 = time.perf_counter() - t0
    s = run_sql(con, "q07_top_per_city")
    rows.append(("q07", "pandas", len(s), len(q07_pd), same(s, q07_pd)))

    # q07 (duckdb)
    t0 = time.perf_counter()
    q07_dd = duckdb.sql("""
        WITH ranked AS (
          SELECT city, subscriber_id, monthly_charges_inr,
                 ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
                 RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                 DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                 AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
          FROM subs)
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
               ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city, row_num""").df()
    t_dd7 = time.perf_counter() - t0
    for c in ["row_num", "rnk", "dense_rnk"]:
        q07_dd[c] = q07_dd[c].astype(int)
    rows.append(("q07", "duckdb", len(s), len(q07_dd), same(s, q07_dd)))

    # q08 (pandas)
    t0 = time.perf_counter()
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    u["prev"] = u.groupby("subscriber_id")["data_gb"].shift(1)
    u["avg3"] = u.groupby("subscriber_id")["data_gb"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    o8 = u[u.month == "2026-10"].copy()
    q08_pd = pd.DataFrame({
        "subscriber_id": o8["subscriber_id"],
        "usage_oct_gb": o8["data_gb"],
        "usage_sep_gb": o8["prev"],
        "usage_change_pct": (100.0 * (o8["data_gb"] - o8["prev"]) / o8["prev"]).round(2),
        "usage_3m_avg_gb": o8["avg3"].round(2)}).sort_values("subscriber_id").reset_index(drop=True)
    t_pd8 = time.perf_counter() - t0
    s = run_sql(con, "q08_usage_trend")
    rows.append(("q08", "pandas", len(s), len(q08_pd), same(s, q08_pd)))

    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    # q01 without LIMIT/OFFSET
    unpaged = pd.read_sql_query(
        "SELECT subscriber_id FROM subscribers WHERE city IN ('Delhi','Pune') "
        "AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%'", con)
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write("%d\n" % len(unpaged))

    # engine timing (informational)
    t0 = time.perf_counter()
    run_sql(con, "q07_top_per_city")
    t_sq7 = time.perf_counter() - t0
    t0 = time.perf_counter()
    run_sql(con, "q08_usage_trend")
    t_sq8 = time.perf_counter() - t0
    t0 = time.perf_counter()
    duckdb.sql("""SELECT subscriber_id, data_gb, LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS p,
                  AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS a
                  FROM usage""").df()
    t_dd8 = time.perf_counter() - t0
    pd.DataFrame([("sqlite", "q07", t_sq7), ("pandas", "q07", t_pd7), ("duckdb", "q07", t_dd7),
                  ("sqlite", "q08", t_sq8), ("pandas", "q08", t_pd8), ("duckdb", "q08", t_dd8)],
                 columns=["engine", "query", "seconds"]).round(4).to_csv(
        "outputs/engine_comparison.csv", index=False)

    print(open("outputs/sql_pandas_reconciliation.csv").read())
    print(open("outputs/q01_unpaged_rows.txt").read())
    print(open("outputs/engine_comparison.csv").read())


if __name__ == "__main__":
    main()