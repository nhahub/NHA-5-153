# Live Demo Walkthrough Guide (HR & Business Stakeholders)
**Milestone 5 · Task 2** | Project NHA-5-153 — Employee Attrition Prediction & Analysis

Use this 10-minute script during the final stakeholder presentation to demonstrate the deployed API, interactive HR dashboard, and real-time drift monitoring end-to-end.

---

## 0. Pre-Demo Setup (2 minutes before presenting)

### Option A — Docker Compose (Recommended, full stack)
```bash
docker compose up --build
```
Wait until all services are up, then open three browser tabs:
1. **HR Dashboard (Streamlit):** http://localhost:8501
2. **API Interactive Docs (Swagger UI):** http://localhost:8000/docs
3. **MLflow Experiment & Registry UI:** http://localhost:5000

### Option B — Local Python Virtual Environment
Open two terminals in the repository root:
```powershell
# Terminal 1 — FastAPI REST Service
.\.venv\Scripts\uvicorn attrition.api:app --host 0.0.0.0 --port 8000

# Terminal 2 — Streamlit HR Dashboard
$env:API_URL = "http://localhost:8000"
.\.venv\Scripts\streamlit run src/attrition/dashboard.py
```

---

## 1. Part 1 — Interactive HR Dashboard (4 minutes)
Open **http://localhost:8501**.

### Step 1A: Single-Employee Risk Assessment (*Check an employee* tab)
1. **High-Risk Persona (New Top Performer):**
   - `Employee ID`: `EMP-1042`
   - `Tenure (years)`: `1.0`
   - `Performance rating`: `5`
   - `Monthly salary`: `4500`
   - Click **Predict attrition risk**.
   - **Talking point:** *"Notice the red High-Risk gauge (~35.7%), the recommended HR action (prioritise a retention conversation), and the bar chart below showing why — short tenure, high performance, and below-median salary all push risk upward."*
2. **Low-Risk Persona (Tenured Employee):**
   - `Tenure (years)`: `12.0`, `Performance rating`: `3`, `Monthly salary`: `8500`.
   - Click **Predict attrition risk**.
   - **Talking point:** *"Risk drops sharply into the green Low-Risk band. Notice that we never ask for Gender, Age, or Job Role — our statistical analysis proved they add zero predictive value, and excluding them keeps scoring fair."*

### Step 1B: Bulk Workforce Scoring (*Batch scoring* tab)
1. Upload `employee_attriton_data_clean.csv` (or a small 50-row sample CSV with `TenureYears`, `PerformanceRating`, `MonthlySalary`).
2. **Talking point:** *"HR can upload an entire department roster, immediately see the High / Medium / Low breakdown, sort highest-risk employees to the top, and download `scored_employees.csv` for manager follow-up."*

### Step 1C: Transparency & Governance (*Model* tab)
1. Show the test metrics (`ROC-AUC 0.577`, `Lift in top 20% = 1.27×`, `Brier 0.187`), risk band thresholds, and the **Limitations** list.
2. **Talking point:** *"We are upfront with stakeholders: this model is a calibrated ranking aid to prioritise stay interviews — never an automated decision tool."*

---

## 2. Part 2 — Real-Time API & Telemetry (2 minutes)
Switch to **http://localhost:8000/docs** (Swagger UI).

1. Expand **`GET /health`** → *Try it out* → *Execute* (shows `"status": "ok"` and active `model_version`).
2. Expand **`POST /predict`** → *Try it out* → send:
   ```json
   {"employee_id": "DEMO-99", "tenure_years": 1.5, "performance_rating": 5, "monthly_salary": 4800}
   ```
   Show the JSON response (`request_id`, `attrition_probability`, `risk_level`, `top_drivers`).
3. **Validation demo:** Change `"performance_rating": 9` (or add `"gender": "Male"`) → Execute → show HTTP `422 Unprocessable Entity` rejecting invalid/unused fields automatically.
4. Open **http://localhost:8000/metrics** to show live Prometheus request counts, latency buckets, and risk-band counters updating in real time.

---

## 3. Part 3 — Live Drift Monitoring & Retraining Gate (3 minutes)
Run these commands in a terminal while sharing your screen:

```powershell
# 1. Simulate a hiring wave + pay freeze (covariate shift)
python -m attrition.monitoring.simulate --scenario covariate_shift --n 2000

# 2. Run the monitoring job
python -m attrition.monitoring.monitor --window-hours 168 --no-notify
```
- **Talking point:** *"Within seconds, the monitor flags CRITICAL drift on `TenureYears` and `MonthlySalary` (PSI > 0.25) and recommends retraining. Switch back to the Streamlit **Monitoring** tab and refresh to see the red alerts and daily risk chart."*

```powershell
# 3. Demonstrate the safe champion/challenger retraining gate (dry-run)
python -m attrition.retrain --dry-run
```
- **Talking point:** *"Retraining never blindly overwrites production. A challenger model must statistically beat the current champion on a paired bootstrap test without regressing overall — and if anything ever goes wrong, `python -m attrition.retrain --rollback` restores the previous champion in one command."*

---

## 4. Clean Up After Demo
Remove the simulated monitoring logs so the workspace stays clean:
```powershell
Remove-Item -Recurse -Force monitoring\
```
