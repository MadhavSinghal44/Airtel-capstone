import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from part_a_ingest import run_ingest
from schema_check import SCHEMA, validate_record, is_missing

MISSING = {"", "NA", "null", "None"}
SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
            "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed",
            "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw():
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def is_miss_series(s):
    return s.str.strip().isin(MISSING)


# ---------------------------------------------------------------- audit
def audit(raw, plans):
    n_exact = int(raw.duplicated().sum())
    dedup = raw.drop_duplicates()
    n_key = int(dedup["subscriber_id"].duplicated().sum())
    ten = pd.to_numeric(raw["tenure_months"].where(~is_miss_series(raw["tenure_months"])), errors="coerce")
    chg = pd.to_numeric(raw["monthly_charges_inr"].where(~is_miss_series(raw["monthly_charges_inr"])), errors="coerce")
    tot = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    in_range = ten.between(1, 72)
    mism = in_range & (chg > 0) & (tot != ten * chg)
    dates = pd.to_datetime(raw["signup_date"], errors="coerce", format="mixed")
    plan_ok = set(plans["plan_id"])
    pid = raw["plan_id"].str.strip()
    rows = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", n_exact),
        ("key_duplicate_rows_after_exact", n_key),
        ("missing_tenure_months", int(is_miss_series(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_miss_series(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_miss_series(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_miss_series(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((ten.notna() & ~in_range).sum())),
        ("monthly_charges_not_positive", int((chg <= 0).sum())),
        ("billing_total_mismatch", int(mism.sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int(((pid != "") & ~pid.isin(plan_ok)).sum())),
    ]
    pd.DataFrame(rows, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)


# ---------------------------------------------------------------- validation
def validate_frame(df, stage):
    counts, bad_rows = {}, 0
    for rec in df.to_dict("records"):
        problems = validate_record(rec, SCHEMA)
        if problems:
            bad_rows += 1
        for p in problems:
            counts[p] = counts.get(p, 0) + 1
    out = [(stage, f, r, c) for (f, r), c in sorted(counts.items())]
    out.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return out


# ---------------------------------------------------------------- cleaning steps
def step1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c == "cancellation_reason":
            continue
        df[c] = df[c].where(~df[c].isin(MISSING), np.nan)
    return df


def step3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    digits = df["phone"].str.replace(r"\D", "", regex=True)
    df["phone"] = digits.str[-10:]
    c = df["contract"].str.lower().str.replace(" ", "-", regex=False)
    df["contract"] = c.replace({"mnth-to-month": "month-to-month"})
    df["city"] = df["city"].str.title()
    return df


def step4_dedupe(df):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates(keep="first")
    exact = n0 - len(df)
    df["_pos"] = range(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_pos"])
    df = df.drop_duplicates("subscriber_id", keep="last")
    stale = n0 - exact - len(df)
    return df.drop(columns="_pos"), exact, stale


def step5_reject(df, plans):
    ok = set(plans["plan_id"])
    miss = df["plan_id"].isna()
    unk = ~miss & ~df["plan_id"].isin(ok)
    rej = [("subscriber", r, "missing_plan_id") for r in df.loc[miss, "subscriber_id"]]
    rej += [("subscriber", r, "unknown_plan_id") for r in df.loc[unk, "subscriber_id"]]
    return df[~miss & ~unk].copy(), rej


def step6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_ten_raw_missing"] = df["tenure_months"].isna()
    df["_chg_raw_missing"] = df["monthly_charges_inr"].isna()
    df.loc[~df["tenure_months"].between(1, 72) & df["tenure_months"].notna(), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def step7_impute(df):
    df = df.copy()
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    med = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(med)
    return df


def step8_dates(df):
    df = df.copy()
    d = pd.to_datetime(df["signup_date"], errors="coerce", format="mixed")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    df = df.copy()
    ok = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = ok & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def step10_write(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(float)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    df = df[SUB_COLS]
    df.to_csv("data/clean/subscribers.csv", index=False)
    return df


def clean_subscribers(raw, plans):
    df = step1_trim(raw)
    df = step2_missing(df)
    df = step3_normalise(df)
    df, exact, stale = step4_dedupe(df)
    df, rejected = step5_reject(df, plans)
    df = step6_numeric(df)
    df = step7_impute(df)
    df = step8_dates(df)
    df = step9_billing(df)
    out = step10_write(df)
    info = {"exact": exact, "stale": stale, "rejected": rejected, "df": df}
    return out, info


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- imputation experiment
def imputation_experiment(sub, clean_info_df):
    ok = clean_info_df[~clean_info_df["_chg_raw_missing"] & ~clean_info_df["monthly_charges_inr_imputed"]]
    ok = ok.sort_values("subscriber_id").reset_index(drop=True)
    n = len(ok)
    rng = random.Random(7)
    hidden = rng.sample(range(n), 200)
    mask = np.zeros(n, dtype=bool)
    mask[hidden] = True
    truth = ok.loc[mask, "monthly_charges_inr"]
    rest = ok.loc[~mask]
    pred_mean = np.full(len(truth), rest["monthly_charges_inr"].mean())
    pred_med = np.full(len(truth), rest["monthly_charges_inr"].median())
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    pred_plan = ok.loc[mask, "plan_id"].map(plan_med).values
    res = [("global_mean", np.abs(truth.values - pred_mean).mean()),
           ("global_median", np.abs(truth.values - pred_med).mean()),
           ("plan_median", np.abs(truth.values - pred_plan).mean())]
    pd.DataFrame(res, columns=["strategy", "mae_inr"]).round(2).to_csv(
        "outputs/imputation_experiment.csv", index=False)


# ---------------------------------------------------------------- main
def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    plans = pd.read_csv("data/plans.csv")
    raw = read_raw()

    audit(raw, plans)
    val = validate_frame(raw, "raw")

    out, info = clean_subscribers(raw, plans)
    sha1 = sha256_file("data/clean/subscribers.csv")
    out2, _ = clean_subscribers(raw, plans)
    sha2 = sha256_file("data/clean/subscribers.csv")

    clean_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    val += validate_frame(clean_str, "clean")
    pd.DataFrame(val, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    # tickets
    tickets = pd.DataFrame(run_ingest())
    keep_ids = set(out["subscriber_id"])
    orphan_t = ~tickets["subscriber_id"].isin(keep_ids)
    rej = list(info["rejected"])
    rej += [("ticket", t, "orphan_subscriber") for t in tickets.loc[orphan_t, "ticket_id"]]
    tickets = tickets[~orphan_t].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id")
    tickets.to_csv("data/clean/tickets.csv", index=False)

    # usage
    usage = pd.read_csv("data/monthly_usage.csv")
    orphan_u = ~usage["subscriber_id"].isin(keep_ids)
    rej += [("monthly_usage", "%s|%s" % (s, m), "orphan_subscriber")
            for s, m in zip(usage.loc[orphan_u, "subscriber_id"], usage.loc[orphan_u, "month"])]
    usage = usage[~orphan_u]
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    pd.DataFrame(rej, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)

    d = info["df"]
    log = {
        "exact_duplicates_dropped": info["exact"],
        "stale_key_duplicates_dropped": info["stale"],
        "rejected_subscribers": len(info["rejected"]),
        "imputed_tenure_months": int(d["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(d["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(d["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(d["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(d["signup_date_invalid"].sum()),
        "subscribers_out": len(out),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": int(orphan_t.sum()),
        "rejected_usage_rows": int(orphan_u.sum()),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    imputation_experiment(out, d)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()