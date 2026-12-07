# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements a reproducible analytics and support prototype over the supplied synthetic subscriber, recharge, ticket and policy data. It contains four connected stages: (A) clean and store the source exports, (B) predict churn with validation-based cost thresholds, (C) segment subscribers and estimate revenue at risk, and (D) classify and extract support tickets, retrieve policy information and create retention briefs.

**Data notice:** All records and policy documents are synthetic and fictional. They are not real Tata Play subscriber records, policy or pricing.

## Reproduce

Use Python 3.11 or 3.12 as specified in the brief. The development runtime available while preparing this repository was Python 3.13.5 (pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, Pydantic 2.13.5 and joblib 1.5.3). The Part D script uses LangChain and Chroma when installed; its local execution in this environment used the documented TF-IDF fallback because package downloads were unavailable.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
python part_a.py
python part_b.py
python diagnostics_b.py
python part_c.py
python part_d.py
```

`generate_data.py` is the supplied generator and prints `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. `mock_llm.py` is the supplied offline mock. Both are kept unmodified. `LLM_MODE=live` switches `llm_client.py` to a configured hosted endpoint; set `LLM_API_KEY` and optionally `LLM_URL` in the environment. No live endpoint is called in the reproduced workflow. Never commit API keys or `.env` files.

The churn grid search performs 225 random-forest fits plus the logistic-regression CV fits and may take several minutes. `features.py` is shared feature engineering for training and subscriber re-scoring; `copilot.py` exposes `build_brief(subscriber_id)` and performs the SQL lookup, model re-score, policy retrieval and Pydantic consistency checks. `diagnostics_b.py` adds the leakage, tree-depth and feature-importance diagnostics after the selected model has been saved.

## Part A

### Raw audit

| Table | Raw shape | Exact duplicate rows | Other findings |
|---|---:|---:|---|
| subscribers | 2,415 × 17 | 15 | 2,400 distinct IDs; 22 city spellings; 6 auto-renew spellings; 6 impossible ages; 99 blank ages; 116 blank payment modes; 516 blank next-cycle recharge values |
| recharges | 13,055 × 6 | 60 | 12,995 distinct recharge IDs; 366 non-numeric amounts; 6 status spellings; 10 subscriber IDs absent from the subscriber export |

Raw subscriber missing values: `age` 99 (4.10%), `payment_mode` 116 (4.80%), `next_cycle_recharge_inr` 516 (21.37%); all other subscriber columns have zero missing values. All six raw recharge columns have zero missing values. Raw subscriber data types are: object for IDs/city/plan/payment/auto-renew/closure request; integer for tenure, add-on count, monthly recharge, channels, support calls and churn; floating point for age, viewing-hour fields and next-cycle recharge. All raw recharge columns are object/string values. Full per-column raw and clean audit tables are committed as `outputs/raw_subscriber_audit.csv`, `outputs/raw_recharge_audit.csv`, `outputs/subscriber_audit.csv` and `outputs/recharge_audit.csv`.

### Cleaning and storage

- Removed 15 exact duplicate subscriber rows: 2,415 → 2,400.
- Normalised city case/spacing and mapped Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi and Hyd→Hyderabad. Final counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245 and Kolkata 156.
- Normalised auto-renew spellings to Yes/No: No 1,355; Yes 1,045.
- Converted six impossible ages to missing; final missing age 104 and missing payment mode 114. No missing values were imputed in Part A.
- Removed 60 exact duplicate recharge rows and 10 rows for unknown subscribers: 13,055 → 12,985.
- Normalised recharge status to lowercase. Rebuilt 364 non-numeric amounts using the subscriber's monthly recharge value. Parsed recharge dates as ISO dates.
- Final recharge statuses: 11,442 success, 1,422 failed and 121 pending. Successful recharge amount: INR 6,457,573.
- Churned subscribers: 514 / 2,400 (21.42%).

Clean CSVs are in `data/clean/`; SQLite tables `subscribers`, `recharges` and `plans` are in `data/tataplay.db`. Four example analytical SQL statements, including a CTE and a window function, are in `sql/queries.sql`; all four are executed from Python and their returned rows are saved in `outputs/sql_query_results.json`.

## Part B

### Problem framing and feature table

The prediction supports a retention-desk decision: contact or make an offer to a subscriber likely to leave in April 2026. The retention desk acts on the risk list with a suitable offer or support intervention. The target is `churned` (binary category). A missed churner costs INR 1,200; an unnecessary offer costs INR 300. Class balance is 514 churners (21.42%) and 1,886 non-churners.

The model uses 12 numeric features (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, viewing-hour and channel features, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`) and four categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`). `recency_days` is missing for 76 subscribers. The post-outcome fields `closure_request_logged` and `next_cycle_recharge_inr` are excluded from every production model.

Split order: 80% train/validation pool and 20% test (stratified, random state 42), then split the pool 75%/25% into train/validation. Final sizes: 1,440 train, 480 validation, 480 test; churners 308, 103 and 103 respectively. Imputers, scalers and encoders are fitted only inside the training pipeline. The validation set selects hyperparameters and thresholds; the test set is used once for final reporting.

### Leakage and preprocessing

| Experiment | Validation accuracy | Churn F1 |
|---|---:|---:|
| Deliberately leaky RF (adds `closure_request_logged` and `next_cycle_recharge_inr`) | 0.983 | 0.961 |
| Correct feature set | 0.823 | 0.514 |

The leaky fields are not known when the prediction is made, so the apparently excellent score is not deployable. The one-hot and scaled training transformation has 31 output columns; the learned median age is 38.0. The scaler's training mean tenure is 22.653 months versus 22.46 months across the full dataset because it sees only the training subset.

### Baseline, tuning and threshold selection

Majority-class baseline on validation: accuracy 0.785, churn F1 0.000. A basic LogisticRegression(max_iter=1000) pipeline scored accuracy 0.833, precision 0.646, recall 0.495 and F1 0.560. An unrestricted decision tree and default random forest each reached training accuracy 1.000; their validation F1 scores were 0.459 and 0.514 respectively. The decision-tree depth sweep (depth / train accuracy / validation F1) is: 1 / 0.815 / 0.434; 2 / 0.832 / 0.413; 3 / 0.839 / 0.408; 4 / 0.844 / 0.422; 5 / 0.863 / 0.529; 6 / 0.883 / 0.545; 7 / 0.908 / 0.488; 8 / 0.924 / 0.489; 9 / 0.944 / 0.468; 10 / 0.957 / 0.440. The widening train/validation gap is evidence of overfitting as the tree becomes more complex.

| Model | Best parameters | CV churn F1 (mean ± std) | Validation cost-optimal threshold | Validation cost |
|---|---|---:|---:|---:|
| Logistic regression | C=100 | 0.507 ± 0.035 | 0.20 | INR 56,400 |
| Random forest | 100 trees, max_depth=8, max_features=5 | 0.439 ± 0.061 | 0.30 | INR 53,100 |

The random forest was selected because its validation cost was lower, which is the specified business objective, even though logistic regression has a higher mean CV F1 and is easier to explain. The forest's threshold was selected on validation data only.

### One-time test evaluation

| TN | FP | FN | TP | Precision | Recall | F1 | Cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |

No action would cost INR 123,600 (1,200 × 103 test churners); offering everybody would cost INR 113,100. The selected model costs about 44.4% of the no-action baseline and meets the required recall/F1/cost bars. The five most important random-forest features are `support_calls_90d` (0.196), `recency_days` (0.091), `tenure_months` (0.082), `n_success_6m` (0.079) and `hd_hours_per_week` (0.067). Logistic-regression signs: support calls positive (+1.075), tenure negative (−0.511), failed recharges positive (+0.211). More support calls and failed recharges raise risk; longer tenure lowers it. The two tuned models were also evaluated on the same test set: logistic regression (TN/FP/FN/TP 275/102/17/86; precision 0.457; recall 0.835; F1 0.591; cost INR 51,000) and random forest (310/67/29/74; precision 0.525; recall 0.718; F1 0.607; cost INR 54,900). The selected pipeline is saved and reloaded, and the original and reloaded test predictions are asserted identical. `outputs/test_scores.csv` contains 480 test subscribers.

## Part C

### K-means

K=4 was selected for the elbow and business interpretability. Inertia always falls as K increases because additional centroids can only reduce within-cluster distance; K=2 has the strongest silhouette because two broad groups are easiest to separate, but neither criterion alone captures the four useful business profiles.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

| Segment | Size | Mean tenure (months) | Weekly hours | Monthly recharge (INR) | Churn rate | Recommended action |
|---|---:|---:|---:|---:|---:|---|
| Budget Light Viewers | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Affordable plan fit and add-on review |
| Established Family Viewers | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Loyalty engagement and family-pack recommendations |
| Premium Enthusiasts | 480 | 34.20 | 33.64 | 942.32 | 10.63% | Premium loyalty and service care |
| At-Risk New Joiners | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Onboarding support and recharge assistance |

Cluster IDs are arbitrary labels, not an ordered scale. The new subscriber (4 months, 15 weekly hours, INR 520 monthly recharge) is assigned to At-Risk New Joiners. Its distance to the four centroids is 1.708, 2.094, 3.117 and 0.153 respectively; the hand calculation agrees with `kmeans.predict`.

### Correlation and spend model

Correlation matrix (hours, HD, sports, channels): `[[1.000, 0.979, 0.947, 0.938], [0.979, 1.000, 0.927, 0.921], [0.947, 0.927, 1.000, 0.891], [0.938, 0.921, 0.891, 1.000]]`. Pairs with absolute correlation above 0.9: hours–HD 0.979; hours–sports 0.947; hours–channels 0.938; HD–sports 0.927; HD–channels 0.921. Sports–channels is 0.891 and is below the threshold. The spend model used 1,886 non-churned subscribers, split into 1,508 training and 378 test rows.

| Model | Best alpha | CV R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso sets `tenure_months`, `hours_watched_per_week` and `channels_watched` coefficients to exactly zero. With strongly correlated predictors, Lasso can retain one representative feature and zero out redundant ones without losing much predictive accuracy. Across five 80% training subsamples, the population standard deviation of the standardised `hours_watched_per_week` coefficient is 1.945 for Linear Regression and 0.896 for Ridge(alpha=30), showing Ridge coefficients are more stable under collinearity.

The 15 highest revenue-at-risk subscribers have combined estimated revenue at risk of INR 8,716.53; 12 of the 15 actually churned in the held-out test labels. This list is built from test-set subscribers whose outcomes are already known, so it demonstrates the ranking method and is not a forward-looking evaluation.

## Part D

### LLM client demonstrations

The offline client returned HTTP 401 for missing authorization and HTTP 404 for a wrong URL. A `max_tokens=3` response was marked `finish_reason=length`. With no prior user turn, “What is my name?” returned “I do not know your name.”; including “My name is Asha.” in the same message history returned “Your name is Asha.” After reset, 30 successful calls required 33 POST attempts: exactly 3 rate limits were recovered. The client retries only 429, with exponential delays of 0.05, 0.10 and 0.20 seconds.

### Ticket classification

146 readable tickets were processed (the four `...` tickets are excluded). Rate-limit retries: 18 recovered calls per independent prompt run.

| Prompt | Valid labels | Correct | Accuracy |
|---|---:|---:|---:|
| Weak | 0/146 | 0 | 0.00% |
| Strong zero-shot | 146/146 | 123 | 84.25% |
| Few-shot (13 examples) | 146/146 | 142 | 97.26% |

Remaining few-shot errors: T0041 (true plan_change, predicted billing), T0094 (true cancellation, predicted signal), T0110 (true signal, predicted cancellation) and T0136 (true signal, predicted cancellation). Each mentions two intents/topics; the classifier needs an explicit primary-intent rule and more mixed-intent examples. Chain-of-thought prompting is useful when a decision needs multi-step evidence or a complex rationale that must be checked. It is unnecessary here because the required output is one of four labels and few-shot examples already improve accuracy substantially.

### Validated extraction

Pydantic converted urgency string `"3"` to integer 3; urgency 9 failed with a `less_than_equal` error on `urgency`; category `refund` failed with a `literal_error` on `category`. Across 150 tickets: 118 valid on first attempt, 28 valid after one retry and 4 `manual_review` (the four unreadable tickets). First-attempt failures: 16 invalid JSON (12 chatty prose plus 4 unreadable), 6 urgency-out-of-range and 10 invalid-category schema failures. Among 146 valid records, 31 request refunds and 75 have a null subscriber ID. The mock recovered 23 rate-limited responses. In production, manual-review records should be routed to a human while preserving the original ticket; no automated account action should occur until the record is validated.

### Policy retrieval and grounding

The five policy files produced 13 chunks at size 400/overlap 60 (cancellation 2, plan change 3, recharge/refund 3, retention offers 3, technical support 2). The code uses Chroma with cosine distance and ONNX MiniLM when Chroma is installed. **Execution note:** package downloads were blocked in the preparation environment, so the committed run used the explicit TF-IDF fallback with domain-synonym routing rather than a MiniLM embedding model. Therefore the committed fallback scores are not Chroma cosine similarities and must not be compared directly with the assignment's reference embedding ranges. With this fallback, the correct policy file was top-1 for 12/12 answerable questions and top-3 for 12/12; keyword baseline was 9/12. The highest-scoring unanswerable question was “Does the company offer a student discount?” because “discount” overlaps with the retention-offers policy even though no student discount is specified. The fallback rejects all four unanswerable questions and returns the exact fallback sentence. The ungrounded prompt returns the same confident invented response for all 16 questions.

The fallback's top-1 score proxy was 0.400 for answerable questions and ranged from 0.000 to 0.093 for unanswerable questions; these are TF-IDF/routing proxy scores, not embedding cosine values. A 0.32 rejection threshold was used in this fallback run. This margin is an implementation-specific proxy and not the required MiniLM calibration. With size 200/overlap 30, 25 chunks were created; the expected fact appeared in the top three chunks for 9/12 answerable questions and 5/12 grounded answers contained the expected fact. Smaller chunks can split a policy sentence or separate a condition from its consequence, reducing the context available to the answerer.

### Retention briefs

All 15 briefs were validated and passed subscriber/risk-band/policy-source consistency checks. Risk bands: 14 High and 1 Medium. Actions: 4 auto-renew setup call plus 7-day grace extension; 4 loyalty discount of 15 percent; 6 free add-on pack for 2 months; 1 no retention offer. Rules: High + at least 3 failed recharges → setup call and grace extension; otherwise High + tenure at least 12 months → 15% loyalty discount; otherwise High → free add-on pack for 2 months; Medium/Low → no offer. Every brief cites `retention_offers_policy.txt`.

## Limitations and Next Steps

1. The dataset and policies are synthetic; the results do not establish real subscriber behaviour or real company policy.
2. The churn model uses one observation/label window and needs temporal back-testing on later months before deployment.
3. The support LLM is a deterministic offline mock, not a production language model.
4. The priority list uses held-out test subscribers whose outcomes are already known, so it is an illustration rather than a prospective evaluation.
5. The committed RAG run used a TF-IDF/domain-routing fallback because Chroma/ONNX packages could not be downloaded in this environment. Re-run Part D with the listed dependencies and ONNX MiniLM to obtain genuine cosine similarities and recalibrate the rejection threshold before relying on retrieval metrics.
6. The current retrieval alias rules and out-of-domain checks are narrow; production use needs a broader evaluation set, human review, and monitoring for false answers and policy changes.
7. The churn model's threshold and segment profiles should be recalibrated as subscriber behaviour, prices and retention actions change.

Next steps: execute the reproduction commands in a Python 3.11/3.12 environment with package access, verify the Chroma/ONNX RAG outputs, then add temporal validation and human-in-the-loop review before any production use.
