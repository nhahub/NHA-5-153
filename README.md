# Employee Attrition Prediction & Analysis (`NHA-5-153`)

An end-to-end data science and MLOps system that identifies employee turnover risk early so HR teams can run proactive, high-ROI retention programmes. Built across **five milestones** — from raw data cleaning and hypothesis testing to MLflow/DVC experiment tracking, a containerized FastAPI + Streamlit deployment, automated drift monitoring, gated retraining, and stakeholder ROI reporting.

---

## Project Highlights

| Metric / Outcome | Result |
|---|---|
| **Dataset** | `49,000` cleaned employee records (`25.57%` historical attrition rate) |
| **Proven Drivers** | `TenureYears` (strongest), `PerformanceRating`, and `MonthlySalary` (Holm-corrected $p < 0.001$) |
| **Key HR Root Cause** | Pay is **not** linked to performance (ANOVA $p = 0.61$) — top performers leave at `30.2%` (`33.4%` for `0–2 yrs` tenure) |
| **Deployed Champion Model** | Calibrated Logistic Regression (`lr_core3`, `v20261125-181258`) — `0.5774` test ROC-AUC, `0.1873` Brier (**23.4% better calibration** than SMOTE baseline) |
| **Fairness by Design** | Excludes `Gender`, `Age`, and `JobRole` (zero predictive signal); API rejects unknown/protected fields (`422`) |
| **Business Impact (Top-20% Band)** | **1.27× lift** (`32.5%` precision); estimated **+\$96.5K incremental value** per 1,000 employees vs. random targeting (break-even save rate `4.2%`) |
| **Engineering Quality** | Docker Compose stack, MLflow Registry, DVC pipeline, GitHub Actions CI/cron, **`42/42` automated `pytest` tests passing** |

---

## System Architecture

```mermaid
flowchart LR
    DATA["Cleaned HR Data\n(49,000 rows)"] --> TRAIN["Training Pipeline\nsrc/attrition/train.py"]
    TRAIN -->|"Params, Metrics, Registry"| MLFLOW["MLflow + DVC\n(champion alias)"]
    TRAIN -->|"joblib + model_card + reference"| MODEL["models/"]
    MODEL --> API["FastAPI REST API\n:8000 (/predict, /metrics)"]
    API --> UI["Streamlit HR Dashboard\n:8501 (Single, Batch, Monitor)"]
    API -->|"JSONL Logs"| MON["Drift & Perf Monitor\nPSI, KS/Chi2, Bootstrap AUC"]
    MON -->|"Alerts"| SLACK["alerts.jsonl + Slack Webhook"]
    MON -->|"Trigger"| RETRAIN["Gated Retraining\nPaired-Bootstrap + Rollback"]
    RETRAIN -->|"Promote if better"| MODEL
```

---

## Milestones & Deliverables

### Milestone 1: Data Collection, Exploration & Preprocessing
| Task | Owner | Deliverable |
|---|---|---|
| T1 Data cleaning | Raghad | [`depi_Project(data_cleaning).ipynb`](depi_Project(data_cleaning).ipynb) → `employee_attriton_data_clean.csv` |
| T2 Transformation | Sama | Same notebook → `employee_attrition_transformed.csv` |
| T3 Data visualization | Youssef | [`notebooks/03_eda_visualization.ipynb`](notebooks/03_eda_visualization.ipynb), [`src/eda_pipeline.py`](src/eda_pipeline.py), `reports/figures/` |
| T4 EDA report | Youssef | [`reports/EDA_Report.md`](reports/EDA_Report.md) |

### Milestone 2: Advanced Data Analysis & Feature Engineering
| Task | Deliverable |
|---|---|
| T1 Statistical analysis & hypothesis testing | [`notebooks/04_statistical_analysis.ipynb`](notebooks/04_statistical_analysis.ipynb), [`src/statistical_analysis.py`](src/statistical_analysis.py), [`reports/Data_Analysis_Report.md`](reports/Data_Analysis_Report.md) |
| T2 Feature selection & importance | [`notebooks/05_feature_selection.ipynb`](notebooks/05_feature_selection.ipynb) |
| T3 Feature engineering & transformation | [`notebooks/Feature Engineering & Transformation.ipynb`](notebooks/Feature%20Engineering%20%26%20Transformation.ipynb) → `transformed_hr_dataset.csv` |
| T4 Advanced visualizations | [`notebooks/Advanced_Visualization_&_Interactive_Dashboards.ipynb`](notebooks/Advanced_Visualization_%26_Interactive_Dashboards.ipynb) |

### Milestone 3: Machine Learning Model Development & Optimization
| Deliverable | Location |
|---|---|
| Model comparison (LR, RF, GB, XGBoost), SMOTE, tuning & evaluation report | [`Milestone3_Model_Development.ipynb`](Milestone3_Model_Development.ipynb) |

### Milestone 4: MLOps, Deployment & Monitoring
| Task | Deliverable |
|---|---|
| T1 MLOps (MLflow + DVC) | [`src/attrition/train.py`](src/attrition/train.py), [`params.yaml`](params.yaml), [`dvc.yaml`](dvc.yaml), [`models/`](models/) |
| T2 Deployment (FastAPI + Streamlit + Docker) | [`src/attrition/api.py`](src/attrition/api.py), [`src/attrition/dashboard.py`](src/attrition/dashboard.py), [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml) |
| T3 Model monitoring & alerting | [`src/attrition/monitoring/`](src/attrition/monitoring/), [`.github/workflows/monitor.yml`](.github/workflows/monitor.yml) |
| T4 Retraining strategy & rollback | [`src/attrition/retrain.py`](src/attrition/retrain.py), [`docs/Monitoring_and_Retraining.md`](docs/Monitoring_and_Retraining.md) |
| MLOps Report | [`reports/MLOps_Report.md`](reports/MLOps_Report.md) |

### Milestone 5: Final Documentation & Presentation
| Task | Deliverable |
|---|---|
| T1 Final project report & business impact | [`reports/Final_Project_Report.md`](reports/Final_Project_Report.md), [`src/attrition/business_case.py`](src/attrition/business_case.py) |
| T2 Stakeholder presentation & live demo | [`presentation/Employee_Attrition_Final_Presentation.pptx`](presentation/Employee_Attrition_Final_Presentation.pptx), [`scripts/build_presentation.py`](scripts/build_presentation.py), [`docs/Live_Demo_Walkthrough.md`](docs/Live_Demo_Walkthrough.md) |
| T3 Future improvements roadmap | Section 6 of [`reports/Final_Project_Report.md`](reports/Final_Project_Report.md) & Slide 12 of the presentation 
| Infograph |[DEPI Infographic – 16 9 (1)](NHA-5-153/DEPI Infographic - 16 9 (1))

---

## Repository Layout

```text
├── .github/workflows/
│   ├── ci.yml                                    # Automated pytest + Docker build CI
│   └── monitor.yml                               # Daily scheduled drift & performance monitor
├── docs/
│   ├── Monitoring_and_Retraining.md              # Production monitoring & rollback runbook
│   └── Live_Demo_Walkthrough.md                  # 10-minute stakeholder live demo script
├── models/
│   ├── attrition_model.joblib                    # Serialized champion sklearn Pipeline
│   ├── model_card.json                           # Metrics, thresholds, lineage & limitations
│   └── reference_sample.csv.gz                   # 10,000-row OOF reference for drift checks
├── notebooks/                                    # M1–M2 EDA, stats, feature engineering & viz
├── presentation/
│   └── Employee_Attrition_Final_Presentation.pptx # 12-slide executive stakeholder deck
├── reports/
│   ├── EDA_Report.md                             # M1 report
│   ├── Data_Analysis_Report.md                   # M2 statistical testing report
│   ├── MLOps_Report.md                           # M4 MLOps, audit & deployment report
│   ├── Final_Project_Report.md                   # M5 comprehensive final report & roadmap
│   ├── figures/                                  # EDA charts
│   └── mlops/                                    # Candidate comparison, ROC/calibration plots, metrics.json
├── scripts/
│   └── build_presentation.py                     # Reproducible PowerPoint generator
├── src/
│   ├── eda_pipeline.py                           # M1 reproducible EDA generator
│   ├── statistical_analysis.py                   # M2 hypothesis-testing pipeline
│   └── attrition/                                # M4–M5 installable MLOps package
│       ├── api.py                                # FastAPI service (/predict, /batch, /outcomes, /metrics)
│       ├── business_case.py                      # Parameterised HR ROI & sensitivity calculator
│       ├── config.py                             # Paths, schema bounds & params.yaml loader
│       ├── dashboard.py                          # Streamlit HR dashboard (4 tabs)
│       ├── data.py                               # Data validation, splitting & log readers
│       ├── features.py                           # Stateless FeatureEngineer transformer
│       ├── modeling.py                           # Candidates, metrics, bootstrap CI & risk bands
│       ├── predictor.py                          # Shared ModelService & what-if explanations
│       ├── retrain.py                            # Champion/challenger retraining & --rollback
│       ├── train.py                              # MLflow-tracked training & model registry
│       └── monitoring/                           # Drift math, monitor job & traffic simulator
├── tests/                                        # 42 unit & integration tests (pytest)
├── Dockerfile                                    # Non-root production container
├── docker-compose.yml                            # API + Dashboard + Monitor + MLflow UI
├── dvc.yaml                                      # Reproducible pipeline DAG
├── params.yaml                                   # Single source of truth for all thresholds
└── pyproject.toml                                # Package metadata & dependencies
```

---

## Quickstart

### Option 1: Docker Compose (Recommended — Full Stack)
```bash
docker compose up --build
```
- **HR Dashboard (Streamlit):** http://localhost:8501
- **REST API & Swagger UI (FastAPI):** http://localhost:8000/docs
- **Prometheus Metrics:** http://localhost:8000/metrics
- **MLflow Tracking & Registry UI:** http://localhost:5000

### Option 2: Local Python Environment (Python 3.10+)
```bash
pip install -e ".[dev]"

# 1. Train & register the champion model in MLflow
python -m attrition.train

# 2. Start the FastAPI service
uvicorn attrition.api:app --host 0.0.0.0 --port 8000

# 3. Launch the Streamlit HR dashboard (in a second terminal)
streamlit run src/attrition/dashboard.py

# 4. Run drift simulation, monitoring & retraining dry-run
python -m attrition.monitoring.simulate --scenario covariate_shift
python -m attrition.monitoring.monitor --window-hours 168
python -m attrition.retrain --dry-run

# 5. Compute custom HR business-case ROI or rebuild the presentation
python -m attrition.business_case --employees 1000 --replacement-cost 36000 --intervention-cost 500 --success-rate 0.20
python scripts/build_presentation.py

# 6. Run the full automated test suite
pytest -q
```

---

## Intended Use & Governance
> The available dataset carries a real but modest predictive signal (test ROC-AUC `0.5774`). This system is designed as a **calibrated risk-ranking aid** to help HR prioritise voluntary retention conversations and stay interviews — **never** as an automated tool for hiring, firing, or individual employment decisions. Protected attributes (`Gender`, `Age`) are excluded from the model and rejected by the API schema.
