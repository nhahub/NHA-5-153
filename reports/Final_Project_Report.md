# Final Project Report: Employee Attrition Prediction & Analysis
**Milestone 5 · Final Documentation** | Project NHA-5-153 | AI & Data Science Track — Round 2

> **Deliverables Index:**
> - EDA Report (M1): [`reports/EDA_Report.md`](EDA_Report.md)
> - Statistical Analysis Report (M2): [`reports/Data_Analysis_Report.md`](Data_Analysis_Report.md)
> - Model Development Notebook (M3): [`Milestone3_Model_Development.ipynb`](../Milestone3_Model_Development.ipynb)
> - MLOps & Deployment Report (M4): [`reports/MLOps_Report.md`](MLOps_Report.md)
> - Monitoring & Retraining Runbook (M4): [`docs/Monitoring_and_Retraining.md`](../docs/Monitoring_and_Retraining.md)
> - Stakeholder Presentation (M5): [`presentation/Employee_Attrition_Final_Presentation.pptx`](../presentation/Employee_Attrition_Final_Presentation.pptx)
> - Live Demo Script (M5): [`docs/Live_Demo_Walkthrough.md`](../docs/Live_Demo_Walkthrough.md)

---

## 1. Executive Summary

Employee turnover is expensive and disruptive: replacing a single departing employee typically costs **50%–200% of their annual salary** in recruiting, onboarding, and lost productivity. This project built an end-to-end, production-ready attrition risk system across five milestones — from raw data cleaning (`50,000` records) to statistical hypothesis testing, machine learning, MLflow/DVC experiment tracking, a containerized FastAPI + Streamlit deployment, automated drift monitoring, and a gated retraining pipeline.

### Headline Results
- **Workforce Attrition Baseline:** Across `49,000` cleaned employee records, **25.57% (`12,530`)** left the company.
- **Three Actionable Drivers Identified:** Statistical testing (Holm-corrected $p < 0.001$) and feature selection proved that only **Tenure**, **Performance Rating**, and **Monthly Salary** carry predictive signal. **Job Role, Gender, and Age have zero effect** on attrition.
- **Root-Cause HR Insight ("Flight of Talent"):** One-way ANOVA ($F = 0.67, p = 0.61$) revealed that **pay is not linked to performance** — rating-5 employees earn the same average salary (~6,000/month) as rating-1 employees. Consequently, top performers leave at **30.2%** (vs. **20.6%** for rating-1), and among rating-5 employees, leavers are not underpaid ($p = 0.30$). Retaining top talent requires career growth and recognition, not just pay adjustments.
- **Calibrated Risk-Ranking Model Deployed:** The deployed champion (`lr_core3`, `v20261125-181258`) achieves **0.5774 test ROC-AUC** (95% CI: `0.5653–0.5884`), improves Brier probability calibration by **23.4%** over the Milestone 3 SMOTE baseline (`0.1873` vs. `0.2447`), excludes protected demographic attributes (`Gender`, `Age`), and concentrates leavers at **1.27× lift** in the top-20% High-risk band (`32.45%` precision vs. `25.57%` base rate).
- **Estimated Business Impact:** Using our parameterised ROI calculator (`python -m attrition.business_case`) on a 1,000-employee organisation (assuming \$36,016 replacement cost, \$500 intervention cost, and 20% intervention success rate), targeting the top 20% High-risk band saves **~13.1 employees/year** for **\$371.8K net value** — delivering **\$96.5K in pure incremental gain** over random outreach and remaining net-positive even at a **5%** retention success rate (break-even: **4.2%**).

---

## 2. Problem Definition & Lifecycle Overview

### Business Objective
Enable HR teams to shift from **reactive exit interviews** to **proactive, targeted retention** by:
1. Quantifying which employee characteristics genuinely drive turnover.
2. Providing a real-time risk-scoring API and self-service HR dashboard that ranks employees into **High / Medium / Low** risk tiers with plain-English risk drivers.
3. Ensuring the deployed model stays reliable over time through automated drift detection, alerting, and gated retraining.

### End-to-End Lifecycle Architecture

```mermaid
flowchart LR
    M1["M1: Cleaning & EDA\n50k -> 49k rows\n14 static + 4 interactive figs"] --> M2["M2: Stats & Features\nt-test, Chi2, ANOVA, Logit\nRFE & Permutation Importance"]
    M2 --> M3["M3: Model Dev\nLR, RF, GB, XGBoost\n5-Fold Stratified CV"]
    M3 --> M4["M4: MLOps & Serving\nMLflow + DVC + FastAPI\nStreamlit + Monitor + Retrain"]
    M4 --> M5["M5: Stakeholder Value\nROI Calculator + Final Report\nExecutive Deck + Live Demo"]
```

---

## 3. Summary Across Milestones 1–4

### 3.1 Milestone 1 — Data Collection, Cleaning & EDA
- **Dataset:** `raw_employee_attrition_data_(inprogress).csv` (`50,000` rows) → `employee_attriton_data_clean.csv` (`49,000` rows, `0` nulls, `0` duplicates).
- **Cleaning actions:** Dropped rows missing the `Attrition` target and duplicates; standardized `Gender` (`M`/`F` → `Male`/`Female`) and `JobRole` casing; replaced invalid ages (`<18` or `>100`) and sentinel/negative salaries (`999999`, `<0`) with medians; enforced `TenureYears <= Age`.
- **Key bug caught & fixed:** The original Task 2 transformation notebook ran on the raw `df` instead of `df_clean`; this was patched so `employee_attrition_transformed.csv` is cleanly derived from `df_clean`.
- **EDA findings:** Early-tenure employees (`0–2 yrs`, 45% of the workforce) leave at **29.2%** vs. **14.2%** at `10+ yrs`. Low-salary quartile leaves at **28.1%** vs. **22.6%** in the top quartile. Combining tenure and performance pushes attrition to **33.4%** for new top performers (`0–2 yrs`, rating 5).

### 3.2 Milestone 2 — Statistical Analysis & Feature Selection
- **Hypothesis testing** ([`src/statistical_analysis.py`](../src/statistical_analysis.py), Holm-corrected $\alpha = 0.05$):
  - **TenureYears:** Leavers have **1.29 fewer years** ($t = -28.99, p < 0.001, d = -0.26$); each extra year lowers adjusted attrition odds by **6.0%** ($\text{OR} = 0.940$).
  - **PerformanceRating:** Leavers are rated **+0.10 higher** ($t = 10.29, p < 0.001$); each rating point raises adjusted odds by **12.1%** ($\text{OR} = 1.121$).
  - **MonthlySalary:** Leavers earn **204 less/month** ($t = -10.11, p < 0.001$); each `+1,000` lowers adjusted odds by **5.3%** ($\text{OR} = 0.947$).
  - **JobRole & Gender:** No association with attrition ($\chi^2\ p_{\text{Holm}} = 1.0$, Cramér's $V \le 0.005$).
  - **One-way & two-way ANOVA:** Pay does **not** vary by job role ($p = 0.92$) or performance rating ($p = 0.61$). The salary gap between leavers and stayers is uniform across roles ($p = 0.97$) but shrinks across performance ratings ($p = 0.026$): from **−346** at rating 1 down to **−63** (not significant, $p = 0.30$) at rating 5.
- **Feature selection** ([`notebooks/05_feature_selection.ipynb`](../notebooks/05_feature_selection.ipynb)): Permutation importance confirmed only `TenureYears` (`+0.0575` ROC-AUC), `MonthlySalary` (`+0.0121`), and `PerformanceRating` (`+0.0121`) contribute positively; `JobRole`, `Age`, and `Gender` are $\le 0$.

### 3.3 Milestone 3 — Model Development & M4 Pre-Deployment Audit
Milestone 3 compared Logistic Regression, Random Forest, Gradient Boosting, and XGBoost with Stratified 5-Fold CV and SMOTE. During our Milestone 4 audit, we verified four critical findings:
1. **The ~0.58 ROC-AUC ceiling is a property of the dataset**, not a modeling flaw — all linear and tree ensembles plateau at `0.575–0.581` CV ROC-AUC because key behavioural features (satisfaction, overtime, manager quality) are absent.
2. **SMOTE degraded probability calibration** (`Brier 0.1873 → 0.2447`) and broke default tree thresholds (Gradient Boosting recall `0.000`, XGBoost recall `0.0016`).
3. **Aggressive threshold lowering (`0.4393`)** produced `38.6%` accuracy and `5,706` false positives (`F1 = 0.4215` vs. `0.4073` for flagging everyone).
4. **No model artifact was persisted** in Milestone 3, and `pd.qcut` in Milestone 2 prevented clean single-row serving.

### 3.4 Milestone 4 — Production MLOps, Deployment & Monitoring
We resolved all four gaps and shipped a complete, tested MLOps platform (`42` automated `pytest` tests passing, verified on a fresh GitHub clone):
- **MLflow + DVC:** `src/attrition/train.py` logs 6 candidates in nested MLflow runs, registers the champion (`employee-attrition-classifier` v1, alias `champion`), tracks data SHA-256 and Git commit, and integrates with `dvc.yaml` + `params.yaml`.
- **Champion Model (`lr_core3`):** Calibrated Logistic Regression on the 3 proven features (`TenureYears`, `PerformanceRating`, `MonthlySalary`), excluding `Age`, `Gender`, and `JobRole`. Outputs calibrated probabilities mapped to percentile risk bands (**High** $\ge 30.25\%$ = top 20%, **Medium** $\ge 26.30\%$ = next 30%, **Low** $< 26.30\%$).
- **Deployment:** FastAPI REST service (`src/attrition/api.py`, 7 endpoints, strict Pydantic validation, Prometheus `/metrics`, JSONL prediction & outcome logging, optional `X-API-Key`) + Streamlit HR Dashboard (`src/attrition/dashboard.py`, 4 tabs) + Docker Compose stack (API, Dashboard, hourly Monitor sidecar, MLflow UI).
- **Monitoring & Retraining:** Automated PSI + KS/$\chi^2$ feature drift, High-risk share & score drift, 24h risk surge, live bootstrap ROC-AUC & calibration checks, Slack webhook alerts, GitHub Actions CI/CD, and paired-bootstrap champion/challenger retraining with one-command `--rollback`.

---

## 4. Business Impact, Turnover Cost Reduction & HR Strategy

### 4.1 Quantifying Financial Value (`src/attrition/business_case.py`)
Because the dataset does not include HR accounting figures, replacement cost, intervention cost, and retention success rate are explicit, editable assumptions. What comes directly from the data is how well the model concentrates leavers into the top risk tiers (measured on the 10,000-row out-of-fold reference sample, base rate `26.05%`).

**Baseline Assumptions (1,000-employee company):**
- Average replacement cost = **\$36,016** (`50%` of the dataset's average annual salary of \$72,032; typical HR range is `50%–200%`).
- Retention intervention cost = **\$500** per flagged employee (manager coaching, stay interview, targeted recognition/review).
- Intervention success rate = **20%** of would-be leavers retained.

| Targeting Tier | Flagged Employees | Model Precision (95% CI) | Lift vs. Random | Leavers Reached (Model vs. Random) | Est. Employees Retained | Net Programme Value | **Incremental Value of Model** | Break-Even Success Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Top 5% | 50 | 35.6% (31.4–39.8%) | **1.37×** | 17.8 vs. 13.0 | 3.6 | \$103.2K | **+\$34.4K** | 3.9% |
| Top 10% | 100 | 33.7% (30.8–36.6%) | **1.29×** | 33.7 vs. 26.1 | 6.7 | \$192.7K | **+\$55.1K** | 4.1% |
| **Top 20% (High Risk)** | **200** | **32.8% (30.7–34.8%)** | **1.26×** | **65.5 vs. 52.1** | **13.1** | **\$371.8K** | **+\$96.5K** | **4.2%** |
| Top 30% | 300 | 32.1% (30.4–33.8%) | **1.23×** | 96.3 vs. 78.2 | 19.3 | \$543.7K | **+\$130.7K** | 4.3% |

**Sensitivity Analysis (Top 20% High-Risk Tier, 1,000 employees, \$36,000 replacement cost):**

| Intervention Success Rate | Net Value (Model-Targeted) | Net Value (Random Targeting) | Pure Model Gain |
|---:|---:|---:|---:|
| **5% (conservative)** | **+\$17,900** | **−\$6,220 (loss)** | **+\$24,120** |
| 10% | +\$135,800 | +\$87,560 | +\$48,240 |
| 20% (base case) | +\$371,600 | +\$275,120 | +\$96,480 |
| 30% (optimistic) | +\$607,400 | +\$462,680 | +\$144,720 |

> **Key Takeaway for Finance & HR:** Even with a modest ROC-AUC (`0.58`), ranking employees outperforms random outreach across every scenario — and at a low 5% intervention success rate, **using the model is the difference between a profitable retention programme and a net loss**.

### 4.2 Recommended HR Retention Playbook

| Risk Segment | Evidence from Analysis | Recommended HR Intervention |
|---|---|---|
| **New Hires (0–2 yrs tenure)** | **29.2%** attrition rate; 45% of workforce | Structured 30/60/90-day onboarding, buddy/mentoring programme, mandatory 6- and 12-month stay interviews. |
| **High Performers (Rating 4–5)** | **30.2%** attrition at rating 5; pay is flat across ratings ($p=0.61$) | Introduce merit-based pay progression, transparent promotion tracks, stretch assignments, and formal recognition. |
| **New High Performers (0–2 yrs + Rating 5)** | **33.4%** attrition (highest-risk cell in the organisation) | Fast-track career-pathing conversations within the first 12 months before external recruiters poach them. |
| **Lower-Paid General Workforce** | **28.1%** attrition in lowest pay quartile; strongest gap among ratings 1–3 | Market-benchmark base pay in the bottom quartile to address pay-driven exits. |
| **Company-Wide Equity** | Attrition is flat across `JobRole` and `Gender` | Apply retention programmes consistently across all roles and demographics; do not target by gender or age. |

---

## 5. Key Challenges, Trade-Offs & Decisions

| Challenge | Decision Made | Why It Mattered |
|---|---|---|
| **Weak predictive signal (`AUC ~0.58`)** | Framed the product as a **calibrated risk-ranking aid** (Low/Medium/High tiers), not an automated decision engine. | Prevents misuse in HR decisions while delivering real lift (`1.27×`) for prioritising stay interviews. |
| **SMOTE probability distortion** | Dropped SMOTE in production; trained calibrated Logistic Regression directly on original class distribution. | Cut Brier error by 23.4% so predicted probabilities reflect real attrition risk (`~25.6%` mean, not `~50%`). |
| **Training/serving skew from `pd.qcut`** | Replaced notebook quantile binning with a stateless sklearn `FeatureEngineer` inside the saved `Pipeline`. | Guarantees identical transformations during CV, single-row API scoring, and batch CSV scoring. |
| **Fairness & governance** | Excluded `Gender`, `Age`, and `JobRole`; API sets `extra="forbid"` to reject those fields explicitly. | Zero accuracy loss (`0.5774` vs `0.5767`) while eliminating protected-attribute risk. |
| **Data quality artefacts** | Documented Age=35 median imputation spike (21.7% of rows) and 660 rows with `TenureYears > Age - 16`. | Informed validation bounds (`TenureYears ∈ [0, 60]`) and created a clear data-engineering backlog. |
| **Packaging bug caught in M4 audit** | Anchored `.gitignore` from `monitoring/` to `/monitoring/` and verified on a fresh GitHub clone (`40/40` tests). | Prevented `src/attrition/monitoring/` from being missing in fresh clones and CI runners. |

---

## 6. Future Improvements Roadmap

### 6.1 Data & Feature Enrichment (Highest Impact — Expected AUC Gain: `+0.10` to `+0.25`)
Because the current 3 features explain only a small share of variance (McFadden pseudo-$R^2 = 0.016$), **better data beats more complex models**:
1. **Engagement & Sentiment:** Quarterly pulse survey scores, job satisfaction, work-life balance, manager effectiveness ratings.
2. **Workload & Behavioural Signals:** Overtime hours, PTO utilisation, commute distance / remote-work ratio, recent team turnover.
3. **Career & Compensation Dynamics:** Time since last promotion, salary growth rate, compa-ratio (pay vs. role midpoint), bonus/equity vesting cliff dates.
4. **Longitudinal History & Missingness Flags:** Track monthly snapshots to unlock trend features and preserve `was_missing` flags during cleaning instead of silent median imputation.

### 6.2 Modeling & Analytical Enhancements
1. **Survival Analysis (Cox Proportional Hazards / Random Survival Forests):** Model *time-to-leave* rather than a static binary label, naturally handling right-censored active employees.
2. **Non-Linear Models on Enriched Data:** Re-evaluate LightGBM / CatBoost / XGBoost and neural tabular models once behavioural and interaction features are added.
3. **Causal Uplift Modeling:** Once HR logs retention interventions alongside `/outcomes`, model *persuadability* (who stays *because* of an intervention) rather than raw attrition risk alone.
4. **SHAP Explainability:** Upgrade from 3-feature what-if attribution to TreeSHAP when higher-dimensional models replace `lr_core3`.

### 6.3 MLOps & Deployment Scalability
1. **Cloud Deployment:** Deploy the Docker containers to **AWS ECS / Google Cloud Run / Azure Container Apps** behind HTTPS + SSO/OAuth2 with autoscaling.
2. **Managed Storage & Telemetry:** Replace local JSONL logs and SQLite MLflow with **PostgreSQL + S3/GCS** artifact storage, plus a managed **Prometheus + Grafana** stack wired to `/metrics`.
3. **HRIS Integration:** Connect Workday / BambooHR webhooks to `/predict/batch` (monthly workforce refresh) and `/outcomes` (automated ground-truth feedback when offboarding occurs).
4. **Automated Shadow & Canary Rollouts:** Run challenger models in shadow mode alongside the champion before promoting via MLflow aliases.
