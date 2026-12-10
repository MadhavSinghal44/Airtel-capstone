import json

import pandas as pd

URG = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}


def main():
    ext = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    ext = ext[ext["status"] == "accepted"]
    tk = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)[
        ["ticket_id", "subscriber_id", "created_at"]]
    sc = pd.read_csv("outputs/churn_scores.csv")
    feat = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    d = ext.merge(tk, on="ticket_id").merge(sc, on="subscriber_id").merge(feat, on="subscriber_id")
    d["u"] = d["urgency"].map(URG)
    d["b"] = d["risk_band"].map(BAND)

    q_urg = d.sort_values(["u", "created_at", "ticket_id"]).head(25)
    q_risk = d.sort_values(["u", "b", "created_at", "ticket_id"]).head(25)

    def rate(q):
        s = q.drop_duplicates("subscriber_id")
        return len(s), float(s["churned"].mean())

    base = float(feat["churned"].mean())
    n_u, r_u = rate(q_urg)
    n_r, r_r = rate(q_risk)

    q_risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
            "churn_probability"]].to_csv("outputs/priority_queue.csv", index=False)
    json.dump({"base_churn_rate": round(base, 4),
               "urgency_only_distinct_subscribers": n_u,
               "urgency_only_churn_rate": round(r_u, 4),
               "risk_aware_distinct_subscribers": n_r,
               "risk_aware_churn_rate": round(r_r, 4),
               "risk_aware_lift": round(r_r / base, 2),
               "urgency_only_low_band_tickets": int((q_urg["risk_band"] == "Low").sum())},
              open("outputs/queue_evaluation.json", "w"), indent=2)
    print(open("outputs/queue_evaluation.json").read())
    print(pd.read_csv("outputs/priority_queue.csv").head(3).to_string())


if __name__ == "__main__":
    main()