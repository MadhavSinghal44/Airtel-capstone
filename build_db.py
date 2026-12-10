import os
import sqlite3

import pandas as pd


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load(con):
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    subs = subs[["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                 "cancellation_reason", "retention_offer_declined", "churned"]].copy()
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    subs["phone"] = subs["phone"].astype(str)
    subs["signup_date"] = subs["signup_date"].replace("", None)
    subs["cancellation_reason"] = subs["cancellation_reason"].replace("", None)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"].replace("", None))
    tickets = tickets.astype(object).where(tickets.notna(), None)
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    for name, df in [("plans", plans), ("agents", agents), ("subscribers", subs),
                     ("tickets", tickets), ("monthly_usage", usage)]:
        df.to_sql(name, con, if_exists="append", index=False)
    con.commit()


def counts(con):
    rows = []
    for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        rows.append((t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]))
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)


def try_insert(con, name, sql, params=()):
    try:
        con.execute(sql, params)
        con.rollback()
        return (name, False, "")
    except sqlite3.IntegrityError as e:
        con.rollback()
        return (name, True, str(e))


def constraint_tests(con):
    ins = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
           "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
           "VALUES (?, ?, ?, 'Delhi', ?, 'one-year', 12, 500, 0, 0, 0)")
    res = [
        try_insert(con, "fk_unknown_plan", ins, ("S9001", "Test A", "9000000001", "P99")),
        try_insert(con, "pk_duplicate", ins, ("S0001", "Test B", "9000000002", "P01")),
        try_insert(con, "unique_phone", ins,
                   ("S9003", "Test C", con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0], "P01")),
        try_insert(con, "not_null_name", ins, ("S9004", None, "9000000004", "P01")),
        try_insert(con, "fk_unknown_subscriber",
                   "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, "
                   "city, agent_id, text) VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', "
                   "'Low', 'Delhi', 'A01', 'x')"),
    ]
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
                "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9005', 'Test D', '9000000005', 'Delhi', 'P01', 'one-year', 12, 500, 0, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9005'").fetchone()
    con.rollback()
    res.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    pd.DataFrame(res, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists("data/care.db"):
        os.remove("data/care.db")
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())
    con.execute("PRAGMA foreign_keys = ON")
    load(con)
    counts(con)
    constraint_tests(con)
    con.close()
    print(open("outputs/db_counts.csv").read())
    print(open("outputs/constraint_tests.csv").read())


if __name__ == "__main__":
    main()