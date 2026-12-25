Applied Machine Learning & Decision Science Projects

End-to-end, reproducible tabular machine learning and SQL pipelines focused on calibrated probabilities, financial decision policies, fairness auditing, and post-deployment monitoring.

1. Credit Card Fraud Detection: Cost-Based Decisions and Drift Monitoring

Notebook: recent_fraud_detection.ipynb
• Problem & Data: Extreme class imbalance (284,807 transactions, 0.17% fraud) evaluated with PR-AUC and paired bootstrap confidence intervals inside leakage-free scikit-learn pipelines.
• Modeling & Calibration: Tuned XGBoost achieved 0.88 PR-AUC and 0.87 F1 (vs. 0.72 F1 for logistic regression), calibrated using isotonic regression and Platt scaling across log-spaced bins.
• Bayes Decision Rule: Replaced a static probability cutoff with a per-transaction expected-loss rule (p × Amount > Review Cost), saving 42% more at €50 per alert (€6,302 vs. €4,437).
• Post-Deployment Monitoring: Implemented a two-sided CUSUM drift monitor comparing expected vs. actual frauds that self-recalibrates upon alarm, saving €455 on the real stream (and €2,186 under synthetic shift, 95% CI €1,763–2,598) over a static model.

2. Credit Risk: From SQL Analysis to a Loan Approval Policy

Notebook: recent_credit_risk_analysis.ipynb
• SQL Data Engineering: Analysed 307,511 loan applications and 1.67 million historical applications using DuckDB (CTEs, joins, window functions), uncovering payment-difficulty rates ranging from 5% to 14% across borrower segments.
• Calibrated Risk & Profit Policy: Compared a logistic scorecard (0.747 AUC) with gradient boosting (0.754 AUC) and derived a break-even approval policy (RATE / (RATE + LGD)), adding an estimated 15% profit across nine pricing and loss scenarios by rejecting the riskiest 14%.
• Human-in-the-Loop & Fairness: Routed uncertain applications (via bootstrap ensemble spread p ± k·σ) to manual underwriting for an estimated 13% additional profit, while keeping protected attributes out of training features and auditing approval parity across groups.
