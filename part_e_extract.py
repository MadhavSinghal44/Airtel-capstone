import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CAT_MAP = {"billing": "billing", "router": "technical", "roaming": "technical",
           "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Returns (status, attempts, failure_reason, result, prompt_chars)."""
    feedback, chars, reason, result = "", 0, "", None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            reason, result = "parse", None
            feedback = "Your previous response was invalid: not a JSON object (%s)." % e
            continue
        problems = check(result)
        if problems:
            reason, result = "validation", None
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return "accepted", attempt, "", result, chars
    return "rejected", max_attempts, reason, None, chars


def main():
    t = pd.read_csv("data/clean/tickets.csv", keep_default_na=False).sort_values("ticket_id").head(300)
    texts = {r.ticket_id: clean_for_prompt(r.text) for r in t.itertuples()}

    before = sum(len(x) for x in t["text"])
    after = sum(len(x) for x in texts.values())
    json.dump({"chars_before": before, "chars_after": after,
               "reduction_pct": round(100 * (before - after) / before, 2)},
              open("outputs/prompt_cleaning.json", "w"), indent=2)

    trade, res2 = [], None
    for m in (1, 2, 3):
        rows, calls, chars = [], 0, 0
        for r in t.itertuples():
            st, att, why, out, c = extract(r.ticket_id, texts[r.ticket_id], m)
            calls += att
            chars += c
            rows.append((r.ticket_id, r.category, st, att, why, out))
        acc = sum(1 for x in rows if x[2] == "accepted")
        trade.append((m, acc, 300 - acc, round(calls / 300, 4), chars))
        if m == 2:
            res2 = rows
    pd.DataFrame(trade, columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                 "prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv", index=False)

    pd.DataFrame([(tid, st, att, why, o["issue_type"] if o else "", o["urgency"] if o else "")
                  for tid, cat, st, att, why, o in res2],
                 columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type",
                          "urgency"]).to_csv("outputs/extraction_results.csv", index=False)

    ok = [(cat, o) for tid, cat, st, att, why, o in res2 if st == "accepted"]
    agree = sum(1 for cat, o in ok if o["issue_type"] == CAT_MAP[cat]) / len(ok)
    json.dump({"accepted": len(ok), "issue_type_agreement": round(agree, 4)},
              open("outputs/extraction_quality.json", "w"), indent=2)
    for f in ["extraction_tradeoff.csv", "prompt_cleaning.json", "extraction_quality.json"]:
        print(open("outputs/" + f).read())


if __name__ == "__main__":
    main()