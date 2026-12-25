Applied Machine Learning & Decision Science Projects

End-to-end, reproducible tabular machine learning and SQL pipelines focused on calibrated probabilities, financial decision policies, fairness auditing, and post-deployment monitoring.

1. Credit Card Fraud Detection: Cost-Based Decisions and Drift Monitoring

Notebook: recent_fraud_detection.ipynb

Problem & Data: Extreme class imbalance (284,807 transactions, 0.17% fraud), evaluated with PR-AUC inside leakage-free scikit-learn pipelines with stratified cross-validation.
Modeling & Calibration: Tuned XGBoost reached 0.88 PR-AUC and 0.86 F1 on the held-out test set (vs. 0.72 F1 for logistic regression). Isotonic regression and Platt scaling were compared by cross-validated Brier score; Platt scaling was selected.
Bayes Decision Rule: Replaced a fixed probability cutoff with a per-transaction expected-loss rule (flag when p × Amount > Review Cost). At €50 per alert it saved €6,302 vs. €4,437 for the best fixed threshold (42% more). At low review costs (€5 per alert) the difference between rules was not statistically distinguishable (paired bootstrap, 2,000 resamples).
Post-Deployment Monitoring: Implemented a two-sided CUSUM drift monitor that compares expected vs. actual frauds and recalibrates on an alarm. On a stream with injected drift (fraud rate ×3 from mid-stream) it detected the shift within two windows. Cost differences vs. a static model were not statistically significant (real stream: €455, 95% CI −€582 to €1,116; injected drift: €85, 95% CI −€931 to €745), and recalibrating after every window was cheaper than alarm-triggered recalibration on this short, two-day dataset.
2. Credit Risk: From SQL Analysis to a Loan Approval Policy

Notebook: recent_credit_risk_analysis.ipynb

SQL Data Engineering: Analysed 307,511 loan applications and 1.67 million previous applications using DuckDB (CTEs, joins, window functions); payment-difficulty rates ranged from 5% to 14% across borrower segments.
Calibrated Risk & Profit Policy: Compared a logistic scorecard (0.740 AUC) with gradient boosting (0.747 AUC, Gini 0.49) and derived a break-even approval policy (approve when p < RATE / (RATE + LGD)). Rejecting the riskiest 14% of applicants added an estimated 15% profit over approving everyone, and the model rule beat a segment-based rule in all nine pricing and loss scenarios.
Human-in-the-Loop & Fairness: Routed uncertain applications (bootstrap ensemble spread, p ± k·σ crossing break-even) to manual underwriting for an estimated 13% additional profit, assuming 75%-accurate underwriters. Gender was excluded from training features, and approval parity was audited by group (approval rate among repayers: 89.5% women vs. 84.7% men).
