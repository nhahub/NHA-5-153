"""Generate the Milestone 5 Stakeholder Presentation (16:9 PowerPoint deck).

Usage:
    python scripts/build_presentation.py

Output:
    presentation/Employee_Attrition_Final_Presentation.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "presentation" / "Employee_Attrition_Final_Presentation.pptx"
EDA_FIG = ROOT / "reports" / "figures"
M2_FIG = ROOT / "reports" / "milestone2" / "figures"
MLOPS_FIG = ROOT / "reports" / "mlops" / "figures"

# Executive colour palette
NAVY = RGBColor(0x16, 0x2B, 0x49)       # primary dark
TEAL = RGBColor(0x1B, 0x7A, 0x8C)       # accent
CORAL = RGBColor(0xD6, 0x45, 0x45)      # high risk / highlight
GREEN = RGBColor(0x2E, 0x9E, 0x5B)      # positive / low risk
AMBER = RGBColor(0xE0, 0x91, 0x00)      # warning / medium risk
SLATE = RGBColor(0x47, 0x55, 0x69)      # secondary text
DARK = RGBColor(0x1E, 0x29, 0x3B)       # body text
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFA)   # slide background
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str = "", page_num: int | None = None) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Thin teal accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.6), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = FONT, Pt(25), True, WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name, p2.font.size, p2.font.color.rgb = FONT, Pt(12), RGBColor(0xCB, 0xD5, 0xE1)

    if page_num is not None:
        ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
        fp = ft.text_frame.paragraphs[0]
        fp.text = f"Employee Attrition Prediction & Analysis (NHA-5-153)   |   Slide {page_num}"
        fp.alignment = PP_ALIGN.RIGHT
        fp.font.name, fp.font.size, fp.font.color.rgb = FONT, Pt(9.5), SLATE


def add_card(slide, left, top, width, height, title: str = "", body: list[str] | None = None,
             accent: RGBColor | None = None, fill_color: RGBColor = CARD_BG) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.adjustments[0] = 0.04
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_color
    rect.line.color.rgb = BORDER
    rect.line.width = Pt(1)

    if accent is not None:
        strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
        strip.fill.solid()
        strip.fill.fore_color.rgb = accent
        strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.26))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.font.name, p.font.size, p.font.bold = FONT, Pt(14.5), True
        p.font.color.rgb = accent or NAVY
        p.space_after = Pt(6)
        first = False
    for line in (body or []):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = line
        p.font.name, p.font.size, p.font.color.rgb = FONT, Pt(12.5), DARK
        p.space_after = Pt(5)


def add_kpi(slide, left, top, width, height, value: str, label: str, sub: str = "", accent: RGBColor = TEAL) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.adjustments[0] = 0.06
    rect.fill.solid()
    rect.fill.fore_color.rgb = CARD_BG
    rect.line.color.rgb = BORDER
    rect.line.width = Pt(1)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.09), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.3), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = value
    p0.font.name, p0.font.size, p0.font.bold, p0.font.color.rgb = FONT, Pt(26), True, accent
    p1 = tf.add_paragraph()
    p1.text = label
    p1.font.name, p1.font.size, p1.font.bold, p1.font.color.rgb = FONT, Pt(12), True, DARK
    if sub:
        p2 = tf.add_paragraph()
        p2.text = sub
        p2.font.name, p2.font.size, p2.font.color.rgb = FONT, Pt(10.5), SLATE


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]],
              highlight_row: int | None = None, font_size: int = 11) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = FONT, Pt(font_size), True, WHITE
    for i, row in enumerate(rows):
        bg = RGBColor(0xE6, 0xF4, 0xF7) if i == highlight_row else (WHITE if i % 2 == 0 else LIGHT_BG)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name, p.font.size = FONT, Pt(font_size)
            p.font.bold = (i == highlight_row) or (j == 0)
            p.font.color.rgb = NAVY if i == highlight_row else DARK


def add_picture_fit(slide, img_path: Path, left, top, max_w, max_h) -> None:
    from PIL import Image

    if not img_path.exists():
        add_card(slide, left, top, max_w, max_h, "Image missing", [str(img_path.name)], CORAL)
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w, h = max_w, max_w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------ Slide 1: Cover
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.95), Inches(1.45), Inches(11.4), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "EMPLOYEE ATTRITION PREDICTION & ANALYSIS"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = FONT, Pt(40), True, WHITE

    p2 = tf.add_paragraph()
    p2.text = "From Workforce Data to Proactive HR Retention & Production MLOps"
    p2.space_before = Pt(14)
    p2.font.name, p2.font.size, p2.font.color.rgb = FONT, Pt(20), RGBColor(0x94, 0xD2, 0xBD)

    p3 = tf.add_paragraph()
    p3.text = "Final Stakeholder Presentation  |  Milestone 5  |  Project NHA-5-153\nAI & Data Science Track — Round 2"
    p3.space_before = Pt(36)
    p3.font.name, p3.font.size, p3.font.color.rgb = FONT, Pt(14), RGBColor(0xCB, 0xD5, 0xE1)

    # Bottom summary strip
    strip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.95), Inches(5.7), Inches(11.4), Inches(1.05))
    strip.fill.solid()
    strip.fill.fore_color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    strip.line.fill.background()
    st = strip.text_frame
    st.word_wrap = True
    sp = st.paragraphs[0]
    sp.text = "49,000 Employees Analysed   •   25.6% Attrition Rate   •   1.27x Risk-Ranking Lift   •   Live API, HR Dashboard & Drift Monitoring"
    sp.alignment = PP_ALIGN.CENTER
    sp.font.name, sp.font.size, sp.font.bold, sp.font.color.rgb = FONT, Pt(14), True, WHITE
    set_notes(s, "Welcome stakeholders. Today we walk through our end-to-end attrition project: business problem, data & statistical insights, deployed risk-ranking system, live demo, financial ROI, and next steps.")

    # ------------------------------------------------------------------ Slide 2: Executive Summary
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Executive Summary", "Key outcomes across all five project milestones", 2)
    add_kpi(s, 0.55, 1.35, 2.9, 1.35, "25.6%", "Historical Attrition", "12,530 of 49,000 employees left", CORAL)
    add_kpi(s, 3.65, 1.35, 2.9, 1.35, "29.2%", "Early-Tenure Risk (0-2 yrs)", "2x higher than 10+ yr staff (14.2%)", AMBER)
    add_kpi(s, 6.75, 1.35, 2.9, 1.35, "1.27x", "Top-20% Ranking Lift", "32.5% precision vs 25.6% base rate", TEAL)
    add_kpi(s, 9.85, 1.35, 2.93, 1.35, "+$96.5K", "Est. Model Gain / 1k Staff", "Incremental ROI vs random targeting", GREEN)

    add_card(s, 0.55, 2.95, 6.0, 3.9, "What We Discovered", [
        "• Only 3 features drive attrition: Tenure (strongest), Performance Rating, and Monthly Salary.",
        "• Job Role, Gender, and Age have zero statistical effect on turnover.",
        "• Critical HR Root Cause: Pay is NOT linked to performance (ANOVA p = 0.61) — rating-5 performers earn the same as rating-1 and leave at 30.2%.",
        "• Early tenure (0-2 yrs) + top performance reaches 33.4% attrition.",
    ], NAVY)
    add_card(s, 6.78, 2.95, 6.0, 3.9, "What We Built & Deployed", [
        "• Calibrated risk-ranking model (lr_core3) tracked in MLflow & DVC — 23.4% better calibration than the SMOTE baseline.",
        "• Fair by design: protected attributes (Gender, Age) are excluded and rejected by the API schema.",
        "• Live FastAPI REST service + Streamlit HR Dashboard (single check, CSV batch scoring, monitoring).",
        "• Automated PSI/KS drift monitoring, Slack alerts, and paired-bootstrap retraining with 1-command rollback.",
    ], TEAL)
    set_notes(s, "Highlight the four headline numbers and emphasize that this is a complete, tested production system—not just a notebook.")

    # ------------------------------------------------------------------ Slide 3: Project Lifecycle
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "End-to-End Data Science Lifecycle", "Structured delivery from raw HR data to monitored production software", 3)
    steps = [
        ("M1 · Cleaning & EDA", NAVY, ["50k -> 49k clean rows", "Fixed T2 raw-data bug", "14 charts + 8 stat tables", "Flagged Age=35 spike"]),
        ("M2 · Stats & Features", TEAL, ["Welch t, Chi2, ANOVA", "Holm correction + CI", "RFE & Perm. Importance", "Isolated 3 core drivers"]),
        ("M3 · Model Dev", AMBER, ["LR, RF, GB, XGBoost", "5-Fold Stratified CV", "SMOTE & threshold study", "Found ~0.58 AUC ceiling"]),
        ("M4 · MLOps & Serving", GREEN, ["MLflow + DVC + Docker", "FastAPI + Streamlit UI", "Drift monitor & alerts", "42/42 automated tests"]),
        ("M5 · Business Value", CORAL, ["Parameterised ROI tool", "HR retention playbook", "Live demo walkthrough", "Future roadmap"]),
    ]
    for idx, (title, col, items) in enumerate(steps):
        add_card(s, 0.55 + idx * 2.48, 1.55, 2.33, 5.2, title, [f"• {x}" for x in items], col)
    set_notes(s, "Walk briefly through how each milestone fed into the next, including how M4 audited and hardened M2/M3 for production.")

    # ------------------------------------------------------------------ Slide 4: EDA Insights
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Data Exploration: Who Is Leaving?", "Early-tenure staff and high performers are the primary turnover hotspots", 4)
    add_picture_fit(s, EDA_FIG / "06_attrition_by_segments.png", 0.55, 1.35, 7.6, 5.45)
    add_card(s, 8.35, 1.35, 4.43, 5.45, "Key Workforce Patterns", [
        "• Tenure is the #1 driver: 0–2 yr employees leave at 29.2% vs. 14.2% for 10+ yr veterans.",
        "• 45% of the entire workforce is in the 0–2 yr bracket — making onboarding the highest-leverage area.",
        "• Lower pay increases turnover: 28.1% in the Low salary band vs. 22.6% in Very High.",
        "• Attrition is uniform across all 5 Job Roles (25.4%–25.7%) and Gender groups (25.5%–26.5%).",
        "• Implication: Retention strategy must be company-wide, focused on early tenure and career progression.",
    ], TEAL)
    set_notes(s, "Point out that the highest-risk tenure group (0-2 years) is also the largest segment of employees.")

    # ------------------------------------------------------------------ Slide 5: Root Cause (Flight of Talent)
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Critical HR Finding: The 'Flight of Talent'", "High performers leave most — because pay is not linked to performance", 5)
    add_picture_fit(s, EDA_FIG / "14_heatmap_salary_x_performance.png", 0.55, 1.35, 6.0, 5.4)
    add_picture_fit(s, EDA_FIG / "12_heatmap_tenure_x_performance.png", 6.75, 1.35, 6.03, 3.3)
    add_card(s, 6.75, 4.8, 6.03, 1.95, "Statistical Proof (Milestone 2)", [
        "• One-way ANOVA: Salary is flat across all 5 performance ratings (F = 0.67, p = 0.61; 0/10 Tukey pairs differ).",
        "• Adjusted Logistic Odds: Each +1 rating point raises attrition odds by +12.1% (p < 0.001).",
        "• Stratified t-test: Among rating-5 staff, leavers are NOT underpaid (p = 0.30) — they leave for growth, not base pay.",
    ], CORAL)
    set_notes(s, "This is the single most actionable insight for HR leadership: top performers earn the exact same average salary as low performers, and new top performers leave at 33.4%.")

    # ------------------------------------------------------------------ Slide 6: Modeling & Calibration
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Model Selection: Why Calibrated Ranking Won", "Removing SMOTE and noise features improved probability calibration by 23.4%", 6)
    add_table(
        s, 0.55, 1.35, 12.23, 2.65,
        ["Candidate Model", "CV ROC-AUC", "Test ROC-AUC", "Brier Score (lower=better)", "Lift @ Top 20%", "Production Verdict"],
        [
            ["lr_core3 (3 features, no SMOTE)", "0.5810", "0.5774", "0.1873", "1.27x", "CHAMPION (Deployed)"],
            ["lr_engineered (6 features)", "0.5806", "—", "0.1871 (CV)", "1.25x (CV)", "Tied; more complex"],
            ["xgb_engineered (XGBoost)", "0.5800", "—", "0.1872 (CV)", "1.26x (CV)", "No gain over linear"],
            ["hgb_engineered (HistGB)", "0.5792", "—", "0.1873 (CV)", "1.24x (CV)", "No gain over linear"],
            ["rf_engineered (Random Forest)", "0.5626", "—", "0.1890 (CV)", "1.16x (CV)", "Lower discrimination"],
            ["M3 Baseline (LR + SMOTE, 24 feats)", "0.5806", "0.5770", "0.2447", "1.27x", "Poor calibration + bias risk"],
        ],
        highlight_row=0, font_size=11,
    )
    add_picture_fit(s, MLOPS_FIG / "calibration_and_gains.png", 0.55, 4.18, 7.2, 2.8)
    add_card(s, 7.95, 4.18, 4.83, 2.8, "Honest Limitations & Governance", [
        "• ~0.58 AUC is a dataset ceiling (satisfaction, overtime, and manager data are absent).",
        "• Used strictly as a ranking aid (High / Medium / Low bands) to prioritise stay interviews.",
        "• Never used for firing, demotion, or individual HR decisions.",
        "• Excludes Age, Gender, and JobRole by design.",
    ], AMBER)
    set_notes(s, "Explain clearly why we chose the simplest, best-calibrated model and why honest framing builds stakeholder trust.")

    # ------------------------------------------------------------------ Slide 7: Production Architecture
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Production MLOps & Deployment Architecture", "Containerized, reproducible stack ready for cloud or on-prem deployment", 7)
    add_card(s, 0.55, 1.4, 3.85, 2.6, "1. Experiment & Data Ops", [
        "• MLflow tracking + Model Registry (champion alias, model signature).",
        "• DVC pipeline (dvc.yaml) & single config file (params.yaml).",
        "• SHA-256 data hashing & Git commit lineage on every run.",
    ], NAVY)
    add_card(s, 4.74, 1.4, 3.85, 2.6, "2. Real-Time Serving", [
        "• FastAPI REST service (:8000) with Pydantic schema validation.",
        "• /predict, /predict/batch (5k rows), /outcomes, /metrics, /health.",
        "• Streamlit HR Dashboard (:8501) for non-technical HR users.",
    ], TEAL)
    add_card(s, 8.93, 1.4, 3.85, 2.6, "3. Monitoring & Retraining", [
        "• Hourly drift monitor (PSI + KS/Chi2, risk surge, live ROC-AUC).",
        "• Slack webhook alerts + daily GitHub Actions cron check.",
        "• Paired-bootstrap challenger gate + 1-command rollback.",
    ], GREEN)
    add_picture_fit(s, MLOPS_FIG / "model_coefficients.png", 0.55, 4.2, 6.2, 2.75)
    add_card(s, 6.95, 4.2, 5.83, 2.75, "Engineering Quality Verified", [
        "• Single Docker Compose command starts API, Dashboard, Monitor, and MLflow.",
        "• 42/42 automated unit & integration tests passing (pytest).",
        "• Verified end-to-end on a fresh GitHub clone + live Uvicorn & Streamlit AppTest checks.",
        "• Optional X-API-Key authentication & non-root Docker container.",
    ], NAVY)
    set_notes(s, "Walk through the three pillars of our MLOps platform and highlight that all 42 tests pass on a fresh clone.")

    # ------------------------------------------------------------------ Slide 8: Live Demo Walkthrough
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Live Demo Walkthrough", "How HR teams and engineers interact with the deployed system", 8)
    add_card(s, 0.55, 1.4, 3.85, 5.35, "1. HR Dashboard (:8501)", [
        "• Single Employee Check:",
        "  Input Tenure=1 yr, Rating=5, Salary=$4.5k -> High Risk (~35.7%) with plain-English risk drivers & HR advice.",
        "",
        "• Batch Roster Upload:",
        "  Upload department CSV -> instant High/Medium/Low counts + downloadable ranked list.",
        "",
        "• Model Card Tab:",
        "  Transparent metrics, thresholds, and usage guardrails.",
    ], TEAL)
    add_card(s, 4.74, 1.4, 3.85, 5.35, "2. FastAPI Swagger (:8000/docs)", [
        "• Live POST /predict call returning JSON probability, risk band, request_id, and top_drivers.",
        "",
        "• Guardrail Demo:",
        "  Sending invalid rating or unused 'gender' field triggers automatic HTTP 422 rejection.",
        "",
        "• Real-Time Telemetry:",
        "  GET /metrics exposes Prometheus counters & latency histograms.",
    ], NAVY)
    add_card(s, 8.93, 1.4, 3.85, 5.35, "3. Drift & Retraining CLI", [
        "• Simulate a hiring wave + pay freeze:",
        "  python -m attrition.monitoring.simulate --scenario covariate_shift",
        "",
        "• Run monitor -> flags CRITICAL drift on Tenure & Salary, recommends retraining.",
        "",
        "• Safe Retraining Gate:",
        "  python -m attrition.retrain --dry-run",
        "  (Promotes only if challenger statistically beats champion.)",
    ], CORAL)
    set_notes(s, "Pause here to run the live demo using docs/Live_Demo_Walkthrough.md (10 minutes total).")

    # ------------------------------------------------------------------ Slide 9: Business Impact & ROI
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Business Impact & Turnover Cost Reduction", "Parameterised ROI per 1,000 employees (assumptions: $36K replacement, $500 outreach, 20% save rate)", 9)
    add_table(
        s, 0.55, 1.38, 12.23, 2.55,
        ["Flagged Tier", "Employees Contacted", "Precision", "Lift", "Leavers Reached (Model vs Random)", "Est. Saved", "Net Value", "Incremental Model Gain"],
        [
            ["Top 5%", "50", "35.6%", "1.37x", "17.8 vs 13.0", "3.6", "$103.2K", "+$34.4K"],
            ["Top 10%", "100", "33.7%", "1.29x", "33.7 vs 26.1", "6.7", "$192.7K", "+$55.1K"],
            ["Top 20% (High Risk)", "200", "32.8%", "1.26x", "65.5 vs 52.1", "13.1", "$371.8K", "+$96.5K"],
            ["Top 30%", "300", "32.1%", "1.23x", "96.3 vs 78.2", "19.3", "$543.7K", "+$130.7K"],
        ],
        highlight_row=2, font_size=11.5,
    )
    add_table(
        s, 0.55, 4.2, 6.2, 2.55,
        ["Success Rate (Top 20%)", "Model Net Value", "Random Net Value", "Model Gain"],
        [
            ["5% (conservative)", "+$17,900", "-$6,220 (loss)", "+$24,120"],
            ["10%", "+$135,800", "+$87,560", "+$48,240"],
            ["20% (base case)", "+$371,600", "+$275,120", "+$96,480"],
            ["30% (optimistic)", "+$607,400", "+$462,680", "+$144,720"],
        ],
        highlight_row=0, font_size=11,
    )
    add_card(s, 7.0, 4.2, 5.78, 2.55, "Why Finance Approves This", [
        "• Break-even retention success rate is just 4.2%.",
        "• At a conservative 5% save rate, model targeting stays profitable (+$17.9K) while random outreach loses money (-$6.2K).",
        "• Run custom HR/finance numbers anytime via:",
        "  python -m attrition.business_case --employees 5000",
    ], GREEN)
    set_notes(s, "Be transparent that cost numbers are editable assumptions—the model's lift comes directly from out-of-fold data.")

    # ------------------------------------------------------------------ Slide 10: HR Retention Strategy
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Actionable HR Retention Strategy", "Translating statistical findings into targeted people-operations programmes", 10)
    add_card(s, 0.55, 1.45, 5.95, 2.5, "1. Strengthen Early-Tenure Onboarding (0–2 yrs)", [
        "• 29.2% attrition across 45% of the workforce.",
        "• Launch 30/60/90-day milestones, peer mentoring, and structured 6- & 12-month stay interviews.",
    ], CORAL)
    add_card(s, 6.83, 1.45, 5.95, 2.5, "2. Reward & Grow High Performers (Rating 4–5)", [
        "• 30.2% attrition at rating 5 (33.4% when tenure <= 2 yrs).",
        "• Introduce merit pay progression, clear promotion ladders, stretch projects, and leadership visibility.",
    ], TEAL)
    add_card(s, 0.55, 4.2, 5.95, 2.5, "3. Benchmark Bottom-Quartile Compensation", [
        "• Lowest salary band leaves at 28.1% vs 22.6% in top band.",
        "• Conduct annual market-rate adjustments for under-market roles (especially ratings 1–3 where pay gap is widest).",
    ], AMBER)
    add_card(s, 6.83, 4.2, 5.95, 2.5, "4. Institutionalise Continuous Feedback Loop", [
        "• Score workforce quarterly via Streamlit / API batch endpoint.",
        "• Feed actual exits back into POST /outcomes so monitoring & retraining adapt to real retention results.",
    ], GREEN)
    set_notes(s, "Connect each HR action directly back to the data findings.")

    # ------------------------------------------------------------------ Slide 11: Monitoring & Retraining
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Keeping the Model Reliable Over Time", "Automated drift detection, alerting, and gated retraining lifecycle", 11)
    add_table(
        s, 0.55, 1.4, 7.6, 5.3,
        ["Monitoring Signal", "Method", "Warning", "Critical"],
        [
            ["Feature Drift (Tenure, Salary, Rating)", "PSI + KS / Chi2", "PSI >= 0.10 & p<0.001", "PSI >= 0.25 & p<0.001"],
            ["High-Risk Share Shift", "Binomial vs 20%", "|delta| >= 5%", "|delta| >= 10%"],
            ["Sudden 24h Risk Surge", "Welch t-test", "delta >= +0.02", "—"],
            ["Live Model Performance", "Bootstrap ROC-AUC", "CI_hi < base - 0.02", "CI_hi < base - 0.04 or 0.52"],
            ["Calibration Shift", "Obs vs Pred rate", "|gap| >= 5%", "—"],
            ["Model Staleness", "Days since trained", "> 90 days", "—"],
            ["Traffic / Data Quality", "Volume & bounds", "<50% vol / >1% bad", ">5% bad rows"],
        ],
        font_size=10.5,
    )
    add_card(s, 8.4, 1.4, 4.38, 5.3, "Retraining & Rollback Policy", [
        "Triggers (any one):",
        "• Critical drift or performance alert",
        "• Model age > 90 days (quarterly)",
        "• >= 1,000 new labelled outcomes",
        "",
        "Promotion Gate (all required):",
        "• Paired-bootstrap AUC gain >= +0.002",
        "• Full hold-out non-inferiority >= -0.010",
        "• Passes strict data validation",
        "",
        "Safety Net:",
        "• Old champion archived automatically",
        "• Instant rollback via --rollback",
    ], NAVY)
    set_notes(s, "Reassure IT and HR leaders that the model is monitored automatically and can never silently degrade or get overwritten by a worse model.")

    # ------------------------------------------------------------------ Slide 12: Future Improvements
    s = prs.slides.add_slide(blank)
    set_bg(s, LIGHT_BG)
    add_header(s, "Future Improvements & Next-Phase Roadmap", "Highest-leverage investments to move from 0.58 AUC to high-precision retention", 12)
    add_card(s, 0.55, 1.45, 3.85, 5.25, "Phase 1 · Richer HR Data\n(Highest Impact: +0.10–0.25 AUC)", [
        "• Engagement & pulse surveys, job satisfaction, work-life balance.",
        "• Overtime hours, PTO usage, commute / hybrid status.",
        "• Time since last promotion, compa-ratio, manager change history.",
        "• Preserve missingness flags & fix upstream Tenure > Age records.",
    ], CORAL)
    add_card(s, 4.74, 1.45, 3.85, 5.25, "Phase 2 · Advanced Modeling", [
        "• Survival Analysis (Cox PH / Random Survival Forests) to predict *when* an employee may leave.",
        "• Re-test LightGBM / CatBoost / Neural Tabular models on enriched features.",
        "• Causal Uplift Modeling to target employees most likely to respond to retention outreach.",
        "• TreeSHAP explanations per employee.",
    ], TEAL)
    add_card(s, 8.93, 1.45, 3.85, 5.25, "Phase 3 · Cloud Scale & HRIS", [
        "• Deploy containers to AWS ECS / GCP Cloud Run / Azure Container Apps with HTTPS + SSO.",
        "• Migrate SQLite/JSONL to PostgreSQL + S3/GCS + Grafana dashboards.",
        "• Direct Workday / BambooHR integration for automated monthly scoring & exit feedback.",
        "• Shadow / canary rollouts.",
    ], NAVY)
    set_notes(s, "Close by emphasizing that Phase 1 (capturing behavioural and engagement HR features) will deliver the single biggest jump in predictive power. Open for Q&A.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    return OUT_PATH


if __name__ == "__main__":
    p = build()
    print(f"Saved presentation: {p} ({p.stat().st_size // 1024} KB)")
