import json
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUM = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
       "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATS = ["line", "contract"]


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    return df


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def main():
    df = load()
    y = df["churned"].values
    X = pd.get_dummies(df[NUM + CATS], columns=CATS, drop_first=True).astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    base = {}

    # 1. split and baseline
    lazy_acc = float((yte == 0).mean())
    base.update({"train_rows": len(Xtr), "test_rows": len(Xte), "train_churners": int(ytr.sum()),
                 "test_churners": int(yte.sum()), "lazy_accuracy": round(lazy_acc, 4),
                 "lazy_recall": 0})

    # 2. leakage
    scan_df = df.copy()
    scan_df["avg_resolution_hours"] = scan_df["avg_resolution_hours"].fillna(
        scan_df["avg_resolution_hours"].median())
    scan_df["cancellation_reason_flag"] = scan_df["cancellation_reason"].notna().astype(int)
    cols = NUM + ["retention_offer_declined", "cancellation_reason_flag"]
    rows = []
    for c in cols:
        a = roc_auc_score(y, scan_df[c])
        s = max(a, 1 - a)
        rows.append(("cancellation_reason" if c == "cancellation_reason_flag" else c,
                     round(s, 4), bool(s >= 0.90)))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        "outputs/leakage_scan.csv", index=False)

    leak = df[["retention_offer_declined"]].copy()
    leak["cancellation_reason_flag"] = df["cancellation_reason"].notna().astype(float)
    Xl = pd.concat([X, leak.astype(float)], axis=1)
    Xltr, Xlte = Xl.loc[Xtr.index], Xl.loc[Xte.index]
    out = []
    for name, (a, b) in {"clean": (Xtr, Xte), "with_leaks": (Xltr, Xlte)}.items():
        m = pipe(LogisticRegression(max_iter=1000, random_state=SEED)).fit(a, ytr)
        auc = roc_auc_score(yte, m.predict_proba(b)[:, 1])
        coef = np.abs(m[-1].coef_[0])
        i = int(coef.argmax())
        others = np.delete(coef, i)
        out.append((name, round(auc, 4), round(float(coef[i]), 4), round(float(np.median(others)), 4)))
    pd.DataFrame(out, columns=["variant", "test_auc", "largest_abs_coefficient",
                               "median_abs_other_coefficients"]).to_csv(
        "outputs/leakage_model_comparison.csv", index=False)

    # 3. model comparison
    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(3), "knn_k5": KNeighborsClassifier(5),
        "knn_k7": KNeighborsClassifier(7), "knn_k9": KNeighborsClassifier(9),
        "knn_k11": KNeighborsClassifier(11),
        "knn_k7_manhattan": KNeighborsClassifier(7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100,
                                               random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100,
                                               random_state=SEED),
    }
    res = []
    for name, m in models.items():
        r = cross_validate(pipe(m), Xtr, ytr, cv=cv, scoring=["f1", "roc_auc", "accuracy"],
                           return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        res.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), auc_m, auc_s,
                    auc_m - 2 * auc_s, auc_m + 2 * auc_s, r["test_accuracy"].mean(),
                    r["train_accuracy"].mean(), r["fit_time"].mean()))
    pd.DataFrame(res, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
                               "cv_auc_low", "cv_auc_high", "cv_accuracy_mean",
                               "train_accuracy_mean", "fit_seconds_mean"]).round(4).to_csv(
        "outputs/model_comparison.csv", index=False)

    # 4. imbalance
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    Atr = sc.fit_transform(imp.fit_transform(Xtr))
    Ate = sc.transform(imp.transform(Xte))
    Asm, ysm = SMOTE(random_state=SEED).fit_resample(Atr, ytr)
    base["smote_train_rows"] = int(len(ysm))
    base["smote_train_churners"] = int(ysm.sum())
    json.dump(base, open("outputs/split_and_baseline.json", "w"), indent=2)

    variants = {"none": (Atr, ytr, LogisticRegression(max_iter=1000, random_state=SEED)),
                "class_weight_balanced": (Atr, ytr, LogisticRegression(
                    max_iter=1000, random_state=SEED, class_weight="balanced")),
                "smote": (Asm, ysm, LogisticRegression(max_iter=1000, random_state=SEED))}
    rows = []
    for name, (a, b, m) in variants.items():
        m.fit(a, b)
        p = m.predict_proba(Ate)[:, 1]
        pred = (p >= 0.5).astype(int)
        rows.append((name, accuracy_score(yte, pred), precision_score(yte, pred),
                     recall_score(yte, pred), f1_score(yte, pred), roc_auc_score(yte, p)))
    pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1",
                                "roc_auc"]).round(4).to_csv("outputs/imbalance_comparison.csv",
                                                           index=False)

    # 5. threshold by money
    lr = pipe(LogisticRegression(max_iter=1000, random_state=SEED)).fit(Xtr, ytr)
    p = lr.predict_proba(Xte)[:, 1]
    grid = [round(0.10 + 0.05 * i, 2) for i in range(13)]

    def table(cost):
        t = []
        for th in grid:
            pred = p >= th
            tp = int((pred & (yte == 1)).sum())
            fp = int((pred & (yte == 0)).sum())
            fn = int((~pred & (yte == 1)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            t.append((th, tp, fp, fn, prec, rec, f1, tp * 0.35 * 4800 - (tp + fp) * cost))
        return pd.DataFrame(t, columns=["threshold", "tp", "fp", "fn", "precision", "recall",
                                        "f1", "net_value_inr"])

    tt = table(500)
    tt.round(4).to_csv("outputs/threshold_table.csv", index=False)
    best = tt.loc[tt["net_value_inr"].idxmax()]
    f1_best = tt.loc[tt["f1"].round(10) == tt["f1"].round(10).max()].iloc[0]  # tie: lower threshold
    chosen_t = float(best["threshold"])
    json.dump({"threshold": chosen_t, "net_value_inr": round(float(best["net_value_inr"]), 2),
               "f1_optimal_threshold": float(f1_best["threshold"]),
               "net_value_at_f1_optimal_inr": round(float(f1_best["net_value_inr"]), 2)},
              open("outputs/chosen_threshold.json", "w"), indent=2)
    t2 = table(1000)
    t2.round(4).to_csv("outputs/threshold_table_cost1000.csv", index=False)

    # 6. coefficients and out-of-fold scores
    pd.DataFrame({"feature": X.columns, "coefficient": lr[-1].coef_[0]}).round(4).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipe(LogisticRegression(max_iter=1000, random_state=SEED)), X, y,
                            cv=cv, method="predict_proba")[:, 1].round(4)
    band = np.where(oof >= chosen_t, "High", np.where(oof >= chosen_t / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof,
                  "risk_band": band}).to_csv("outputs/churn_scores.csv", index=False)
    summ = {"oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": chosen_t,
            "rows_per_band": {b: int((band == b).sum()) for b in ["High", "Medium", "Low"]},
            "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4)
                                    for b in ["High", "Medium", "Low"]}}
    json.dump(summ, open("outputs/churn_scores_summary.json", "w"), indent=2)
    for f in ["split_and_baseline.json", "chosen_threshold.json", "churn_scores_summary.json"]:
        print(f, open("outputs/" + f).read())


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("done in %.0fs" % (time.time() - t0))