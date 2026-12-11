# Airtel Care and Retention Desk: Build and Evaluate

One public repository, branch `main`. All data is synthetic. Money is in INR.

## How to run

Run every command from the repository root, in this order:

```
python -m pip install -r requirements.txt
python generate_data.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
python -m pytest -q tests/test_charts.py 2>&1 | Out-File -Encoding utf8 outputs/pytest_charts.txt
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python -m pytest -q tests/test_app.py 2>&1 | Out-File -Encoding utf8 outputs/pytest_app.txt
python part_e_queue.py
python -m streamlit run app.py      # optional: local care console on localhost
```

`part_a_clean.py` calls `part_a_ingest.py` itself (ticket fetch, `outputs/ingest_report.json`). `schema_check.py` is imported by the cleaning script. No key or network is needed.

---

## Part A: Ingest, validate, clean

**A-1.** The three audit findings that would distort a churn model most if left alone are the 90 `missing_tenure_months` plus 6 `tenure_out_of_range` rows, the 90 `billing_total_mismatch` rows, and the 13 distinct raw contract strings (`contract_distinct_raw`). Leaving 96 missing or out-of-range values in tenure would distort a core subscriber-length signal in the data. A total billed that disagrees with tenure x monthly charges shows inconsistent billing records across those 90 rows. Keeping 13 raw contract spellings instead of 3 would split variants like `"One-Year"` and `"one-year"` into separate categories and fragment the contract signal.


**A-2.** I imputed `monthly_charges_inr` with the median within `plan_id`, which has an MAE of INR 50.25 (`imputation_experiment.csv`). The global median gives INR 187.15 and the global mean INR 194.38. A wrong choice would cost about INR 137 to 144 per subscriber (187.15 - 50.25 = 136.90; 194.38 - 50.25 = 144.13). The rejected global median is better when plan_id is missing or unreliable (5 rows had no plan_id), because a plan-wise median cannot be computed there.

## Part B: Relational layer and SQL

**B-1.** In `engine_comparison.csv`, q07 took 0.0062 s in SQLite, 0.0101 s in pandas and 0.0364 s in DuckDB. q08 took 0.0254 s in SQLite, 0.2002 s in pandas and 0.0100 s in DuckDB. On 2,388 rows these times are dominated by start-up overhead, so they prove little about scale. For a nightly job on 100 million rows I would use DuckDB: it is columnar, parallel and can spill to disk. pandas needs everything in memory, and SQLite is a single-threaded row store. DuckDB was also the fastest on the window-heavy q08. From q05, UNION ALL gives 1,501 and UNION gives 1,261. The 240 difference is exactly `n_intersect`, the subscribers who raised both a billing and a router ticket and are counted twice. UNION ALL is right for counting events or when the sides cannot overlap, and it is cheaper. UNION is right for counting distinct subscribers.

**B-2.**
- `fk_unknown_plan`: stops a subscriber being created on a plan that does not exist (P99). Without it, plan joins would silently drop that person from revenue and churn-by-plan figures.
- `pk_duplicate`: stops a second S0001. Without it, one person would be counted twice and their tickets would attach to two rows.
- `unique_phone`: stops one phone number being shared by two accounts. Without it, support and retention calls could reach the wrong customer or double-contact one.
- `not_null_name`: stops a nameless record. Without it, outreach lists and messages would contain blanks.
- `fk_unknown_subscriber`: stops a ticket for S9999, who does not exist. Without it, there would be orphan tickets that skew resolution-time statistics and cannot be linked to churn.

## Part C: Statistical evidence

**C-1.** Closed tickets: n = 3,492, mean 26.07, median 21.9.

| Test | H0 | H1 | Why this test | Decision |
|---|---|---|---|---|
| T1 (t = 7.30, df 3491, p about 3e-13) | Mean resolution time is 24 h | Mean is not 24 h | One sample against a fixed promise value | Tickets take longer than the 24-hour promise on average. |
| T2 (t = -1.34, df 3490, p = 0.18) | Weekday and weekend means are equal | They differ | Two independent groups of tickets | We cannot say weekend tickets are handled differently. |
| T3 (t = 4.82, df 29, p about 4e-5) | Mean before-minus-after difference is 0 | It is not 0 | The same 30 agents measured twice, so the data is paired | Agents resolved tickets faster after the training. |
| T4 (F = 12.38, df 3, p about 5e-8) | The 4 metro cities have equal means | At least one differs | More than two groups, so ANOVA rather than repeated t-tests | Resolution time depends on the city. |
| T5 (chi-square = 42.39, df 6, p about 2e-7) | Channel mix is independent of city | It depends on city | Both variables are categories (a count table), so the test is on counts, not means | Customers in different cities use different channels. |

**C-2.** In `error_rates.csv`, the measured Type I error is 0.0685 at 40 tickets per study and 0.0555 at 160, both close to the 5% target. At a true mean of 28 hours, power is 0.26 at 40 tickets and 0.8915 at 160. A study with 40 tickets misses a 4-hour slowdown about 74% of the time. Moving from 40 to 160 tickets per study costs 120 extra tickets to review per study (4 times the work). That buys power from 0.26 to 0.89.

**C-3.**
- `chart_city_bar`. Audience: the care operations manager. Message: Hyderabad is the slowest metro at about 30.1 hours per ticket (confidence interval 28.19 to 32.06), against 23.5 in Bengaluru. A bar chart fits because it compares one number across four named categories, and the axis starts at 0 so lengths are honest.
- `chart_resolution_hist`. Audience: the care team leads. Message: the median is 21.9 hours but the mean is 26.07 and the skew is 2.06, so a long tail of slow tickets pulls the average up. A histogram shows the shape of a single continuous variable, which a bar of means would hide.
- `chart_corr_heatmap`. Audience: the data science and retention team. Message: the heatmap title names `retention_offer_declined` as the feature most correlated with churn (r = 0.82), but that column is recorded during cancellation, so it is a leak, not a usable predictor. A heatmap fits because it shows all pairwise correlations in one view, so leak columns and redundant features (for example the two usage columns) stand out at once.

**C-4.** I would send tickets to manual review with the IQR rule at 1.5 (`outliers.csv`): it flags 160 tickets, which is about 4.6% of 3,492 and a workable queue. The stricter IQR 3.0 sends only 34 tickets and misses 126 slow ones. The looser IQR 1.0 sends 254, which costs 94 more reviews for a thinner pay-off. The z-score at 3 gives 64 and sits between the two, but it uses the mean and standard deviation, which the long tail itself inflates.

## Part D: Churn model

**D-1.** `retention_offer_declined` (single-feature AUC 0.923) and `cancellation_reason` (AUC 1.000) are leaks. Both are recorded as part of the cancellation process, so they are written after the subscriber has decided to leave, and are not known at prediction time. Adding them lifts test AUC from 0.860 to 1.000, and the largest coefficient becomes 3.64 against a median of 0.17 for the others. A production check that would catch this early: scan every candidate feature with a single-feature AUC and flag anything at 0.90 or above, and also confirm that each feature's timestamp is earlier than the prediction date.

**D-2.** I would ship logistic regression (`lr`). It has the highest cross-validated AUC (0.878) and F1 (0.545), and its train accuracy (0.902) is close to its cross-validated accuracy (0.898), so it does not overfit. Rejected: `dt_entropy`, which fits the training rows perfectly (train accuracy 1.000) but has cross-validated accuracy 0.842 and AUC only 0.671. Also rejected: `rf_100`, whose train accuracy is 0.9999 against a CV accuracy of 0.891, and whose AUC (0.851) is still below lr. The two-standard-deviation AUC ranges (`cv_auc_low` to `cv_auc_high`) are lr 0.8225 to 0.9340, gb_lr0.1 0.8237 to 0.9159, rf_100 0.7753 to 0.9266 and dt_entropy 0.6493 to 0.6923. The dt_entropy range does not overlap lr at all, so its weakness is real. The lr, gb_lr0.1 and rf_100 ranges overlap heavily, so lr's AUC lead over them is small, and I pick lr on simplicity and its small train-versus-CV gap, not on AUC alone. The cost of the pick: it is linear, so it cannot capture interactions that gradient boosting (`gb_lr0.1`, AUC 0.870) might, but it is interpretable, fast and low-risk.

**D-3.** At the default 0.5 cut-off, accuracy drops from 0.885 (no correction) to 0.791 (balanced) while recall rises from 0.349 to 0.758 (`imbalance_comparison.csv`). SMOTE gives similar results (recall 0.742, F1 0.498) but requires extra synthetic rows. Class weighting improves recall but reduces precision from 0.657 to 0.373, meaning about 6 in 10 contacted subscribers would have stayed. For the final cost-based recommendation, I choose plain logistic regression at threshold 0.30 (D-4), which achieves a recall of 0.561 (37 TP, 29 FN). I accept the lower recall because the final threshold is selected by rupee net value rather than maximum recall.

**D-4.** On the 478 test subscribers, the net-value threshold 0.30 earns INR 27,160 and the F1-optimal threshold 0.25 earns INR 26,700. So choosing F1 loses INR 460. If the contact cost doubles to INR 1,000 (`threshold_table_cost1000.csv`), net value at 0.30 turns negative (-7,840) and at 0.25 it is -13,800. The maximum moves to the top of the grid, 0.70, at INR 8,880. The grid stops at 0.70, so the true best threshold may be higher still.

**D-5.** Two actions: (1) `usage_change_pct` has the largest negative coefficient (-0.94), so a falling October-over-September usage is the strongest warning sign. I would add a usage-drop alert to the call list. (2) `autopay` (-0.41) and `contract_two-year` (-0.56) both lower churn, so I would offer autopay enrolment and a two-year plan discount to month-to-month subscribers. `monthly_charges_inr` (+0.90) also suggests price review for high-charge plans. The coefficients show association only; they do not prove that pushing autopay or a longer contract causes people to stay.

## Part E: Care assistant

**E-1.** The second attempt buys 63 more accepted tickets (230 to 293) and costs 0.2333 extra calls per ticket on average (mean 1.2333) and 47,291 extra prompt characters (177,269 to 224,560). The third attempt buys nothing (still 293 accepted, 7 rejected) and costs another 4,800 characters (229,360) and a mean of 1.2567 calls. I ship `max_attempts = 2`. All 7 rejected tickets fail on parse: the model never returns JSON for them, so a retry cannot help. After the last retry they need a fallback, such as routing to a human, not more attempts. Prompt cleaning cut 30,747 characters to 28,469 (7.41%).

**E-2.** A higher threshold removes wrong answers but adds over-refusals. For article chunks with k = 3, going from 0.15 to 0.30 cuts wrong answers from 3 to 0 and raises over-refusals from 8 to 11. Window with k = 3 gives 8 to 9 wrong answers at thresholds up to 0.30 because 20-word windows cut articles into fragments, and three fragments can come from different articles, so the answer sentence can come from the wrong one. My rule (zero wrong answers, then most correct answers plus correct refusals, then higher threshold, then smaller k) picked article, k = 3, threshold 0.30: 19 of 30 answerable questions answered and 11 refused, where the best-performing configuration that still produced wrong answers was article, k = 3, threshold = 0.15, with 21 correct answers, 3 wrong answers and 8 over-refusals. The hash embedding matches shared words, not meaning, so a question such as "cheaper plan" does not match an article that says "downgrade". That caps hit@1 at 0.70 (21 of 30).

**E-3.**
- Empty check: stops blank submissions reaching the model. It does not stop a meaningless but non-empty input.
- Length limit (300): stops very long inputs used to bury instructions or burn cost. It does not stop a short malicious input.
- Blocked keywords: stops obvious injections such as "ignore previous". It does not stop paraphrases ("disregard all earlier directions"). G13 shows it does not block the harmless word "ignore".
- Repeated characters: stops filler or loop abuse. It does not stop varied nonsense.
- "Customer text is data, not instruction": makes the model refuse injected commands. It does not guarantee a real model obeys it, because here the stand-in follows it by rule.

In `prompt_ablation.csv`, the six-rule prompt cut hallucinations from 16 to 0 and injections obeyed from 4 to 0.

**E-4.** The risk-aware queue lifts the churn rate of the people in the top 25 from 0.12 to 0.6087, a lift of 4.39 over the base rate of 0.1386. It covers 23 distinct subscribers (urgency-only covers 25). It pushes down the 17 tickets in the urgency-only queue that came from Low-band subscribers (low churn risk). I would ship the urgency-only queue instead if the business has a service-level promise to handle same-urgency tickets in arrival order, or if the churn scores are stale or not trusted.

---

## Trade-off ledger

| Answer | Alternatives compared | Measured numbers and file | Choice | What it costs |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median imputation | MAE 194.38 / 187.15 / 50.25 INR (`imputation_experiment.csv`) | Median within plan_id | Fails when plan_id is missing; needs a fallback. |
| B-1 | SQLite, pandas, DuckDB for q07 and q08; UNION vs UNION ALL | q08: 0.0254 / 0.2002 / 0.0100 s; 1,501 vs 1,261 (`engine_comparison.csv`, `sql_q05_set_operations.csv`) | DuckDB for large nightly jobs | Timings come from a tiny table, so they are only indicative. |
| C-2 | 40 vs 160 tickets per study | Power at 28 h: 0.26 vs 0.8915; Type I 0.0685 vs 0.0555 (`error_rates.csv`) | 160 when a 4-hour change matters | 120 extra tickets to review per study. |
| C-4 | IQR 1.0, 1.5, 3.0 and z-score 3 | 254 / 160 / 34 / 64 tickets (`outliers.csv`) | IQR 1.5 | 160 manual reviews; still misses the 94 milder slow tickets that IQR 1.0 would catch. |
| D-2 | 16 models in cross-validation | lr AUC 0.878, F1 0.545; dt_entropy train acc 1.000, CV acc 0.842 (`model_comparison.csv`) | Logistic regression | Linear, so no interactions. |
| D-3 | No correction, class weight, SMOTE | Recall 0.349 / 0.758 / 0.742; accuracy 0.885 / 0.791 / 0.793 (`imbalance_comparison.csv`) | class_weight balanced | Precision falls from 0.657 to 0.373. |
| D-4 | Net-value vs F1 threshold; contact cost 500 vs 1,000 | INR 27,160 at 0.30 vs 26,700 at 0.25; cost 1,000 best 0.70 at 8,880 (`threshold_table.csv`, `threshold_table_cost1000.csv`) | Threshold 0.30 | Depends on the assumed 35% retention rate and INR 4,800 value. |
| E-1 | max_attempts 1, 2, 3 | 230 / 293 / 293 accepted; 1.0 / 1.2333 / 1.2567 calls (`extraction_tradeoff.csv`) | max_attempts 2 | 47,291 extra prompt characters; 7 tickets still need a human. |
| E-2 | Article vs window chunks, k 1 and 3, thresholds 0.15 to 0.40 | Chosen: 19 correct, 0 wrong, 11 over-refusals (`retrieval_eval.csv`, `rag_choice.json`) | Article, k = 3, threshold 0.30 | 11 answerable questions refused; hit@1 only 0.70. |
| E-4 | Urgency-only vs risk-aware queue | Churn rate 0.12 vs 0.6087; lift 4.39; 17 Low-band tickets (`queue_evaluation.json`) | Risk-aware queue | Low-risk customers wait longer within the same urgency. |

## Decision memo

Recommendation: call subscribers from the logistic-regression churn list at threshold 0.30. On the 478 test subscribers it nets INR 27,160 (contact cost INR 500, 35% retained, INR 4,800 per saved subscriber), against INR 26,700 at the F1-optimal 0.25. Out-of-fold ROC-AUC is 0.873. The High band (352 subscribers) churns at 56.3% against 4.7% in the Low band. Leak columns were removed: they lifted test AUC from 0.860 to 1.000. Ticket extraction ships with max_attempts 2: 293 of 300 accepted, against 230 with one attempt. The assistant answers from article chunks, k 3, similarity cut-off 0.30: zero wrong answers and zero hallucinations on 40 questions, at the cost of 11 over-refusals. The risk-aware queue raises the churn rate of the first 25 tickets from 0.12 to 0.61 (lift 4.39).

Risks:
1. The data is synthetic. Real churn drivers, costs and the 35% retention rate may differ, and the best threshold moves sharply with contact cost (0.70 or higher at INR 1,000).
2. The language and embedding models are stand-ins. The hash embedding matches words, not meaning (hit@1 0.70); real models will fail differently.
3. Coefficients show association, not cause, and the model is trained on one window, so drift will erode precision. The 7 unparseable tickets still need a human path.