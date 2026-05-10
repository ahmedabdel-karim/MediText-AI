"""
MediText AI 🧠 — Medical NLP Assistant
Streamlit Dashboard
"""

import streamlit as st
import random
import time
import re
from collections import Counter

# ─── Page Config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MediText AI 🧠",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────

def inject_css(dark_mode: bool):
    """Inject all custom CSS. Switches palette based on dark_mode flag."""

    if dark_mode:
        bg       = "#0d1117"
        surface  = "#161b22"
        card     = "#21262d"
        border   = "#30363d"
        text_main = "#e6edf3"
        text_sub  = "#8b949e"
        accent   = "#58a6ff"
        accent2  = "#1f6feb"
        header_bg = "#0d1117"
    else:
        bg       = "#f0f5ff"
        surface  = "#ffffff"
        card     = "#ffffff"
        border   = "#d0e0ff"
        text_main = "#0f1e3d"
        text_sub  = "#4a5a80"
        accent   = "#1a56db"
        accent2  = "#0a3599"
        header_bg = "#0a2472"

    st.markdown(f"""
    <style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    /* ── Root Reset ── */
    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {bg} !important;
        font-family: 'DM Sans', sans-serif;
        color: {text_main};
    }}
    [data-testid="stSidebar"] {{
        background-color: {surface} !important;
        border-right: 1px solid {border};
    }}
    [data-testid="stHeader"] {{
        background-color: {header_bg} !important;
    }}

    /* ── Hide Streamlit Branding ── */
    #MainMenu, footer, header {{ visibility: hidden; }}

    /* ── Hero Banner ── */
    .hero-banner {{
        background: linear-gradient(135deg, #0a2472 0%, #1a56db 55%, #38bdf8 100%);
        border-radius: 18px;
        padding: 36px 44px;
        margin-bottom: 32px;
        display: flex;
        align-items: center;
        gap: 20px;
        box-shadow: 0 8px 32px rgba(26,86,219,.30);
        position: relative;
        overflow: hidden;
    }}
    .hero-banner::after {{
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 200px; height: 200px;
        background: rgba(255,255,255,.06);
        border-radius: 50%;
    }}
    .hero-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.6rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        line-height: 1.1;
    }}
    .hero-subtitle {{
        font-size: 1rem;
        color: rgba(255,255,255,.80);
        margin: 6px 0 0 0;
    }}
    .hero-badge {{
        background: rgba(255,255,255,.15);
        border: 1px solid rgba(255,255,255,.25);
        border-radius: 8px;
        padding: 4px 12px;
        font-size: 0.75rem;
        color: #fff;
        letter-spacing: .06em;
        font-weight: 600;
        margin-top: 10px;
        display: inline-block;
    }}
    .brain-icon {{
        font-size: 4.5rem;
        filter: drop-shadow(0 4px 12px rgba(0,0,0,.25));
    }}

    /* ── Section Headers ── */
    .section-label {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        color: {accent};
        margin-bottom: 8px;
    }}

    /* ── Cards ── */
    .card {{
        background: {card};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 24px 26px;
        height: 100%;
        box-shadow: 0 2px 12px rgba(0,0,0,.05);
        transition: box-shadow .2s ease;
    }}
    .card:hover {{ box-shadow: 0 6px 24px rgba(26,86,219,.12); }}
    .card-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        color: {text_main};
        margin: 0 0 16px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    /* ── Classification Badge ── */
    .verdict-yes {{
        background: linear-gradient(135deg, #065f46, #10b981);
        color: #fff;
        border-radius: 12px;
        padding: 14px 20px;
        text-align: center;
        margin-bottom: 16px;
    }}
    .verdict-no {{
        background: linear-gradient(135deg, #7f1d1d, #ef4444);
        color: #fff;
        border-radius: 12px;
        padding: 14px 20px;
        text-align: center;
        margin-bottom: 16px;
    }}
    .verdict-maybe {{
        background: linear-gradient(135deg, #78350f, #f59e0b);
        color: #fff;
        border-radius: 12px;
        padding: 14px 20px;
        text-align: center;
        margin-bottom: 16px;
    }}
    .verdict-label {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: .04em;
    }}
    .verdict-sub {{
        font-size: 0.78rem;
        opacity: .85;
        margin-top: 2px;
    }}

    /* ── Entity Tags ── */
    .tag-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
    }}
    .tag-disease {{
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.82rem;
        font-weight: 500;
    }}
    .tag-symptom {{
        background: #fff7ed;
        color: #9a3412;
        border: 1px solid #fdba74;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.82rem;
        font-weight: 500;
    }}
    .tag-treatment {{
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.82rem;
        font-weight: 500;
    }}
    .tag-category {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .08em;
        margin-bottom: 6px;
        color: {text_sub};
    }}

    /* ── Summary ── */
    .summary-text {{
        font-size: 0.95rem;
        line-height: 1.75;
        color: {text_main};
        background: {"rgba(26,86,219,.06)" if not dark_mode else "rgba(88,166,255,.06)"};
        border-left: 3px solid {accent};
        border-radius: 0 10px 10px 0;
        padding: 16px 18px;
    }}

    /* ── Confidence Bar Label ── */
    .conf-row {{
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: {text_sub};
        margin-bottom: 4px;
    }}
    .conf-pct {{
        font-weight: 700;
        color: {accent};
    }}

    /* ── Input area styling ── */
    textarea {{
        border-radius: 10px !important;
        border: 1px solid {border} !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.93rem !important;
    }}
    textarea:focus {{
        border-color: {accent} !important;
        box-shadow: 0 0 0 3px rgba(26,86,219,.15) !important;
    }}

    /* ── Button ── */
    .stButton > button {{
        background: linear-gradient(135deg, #1a56db, #0a3599) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 32px !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        letter-spacing: .03em !important;
        cursor: pointer !important;
        transition: opacity .18s ease, transform .15s ease !important;
        width: 100%;
    }}
    .stButton > button:hover {{
        opacity: .88 !important;
        transform: translateY(-1px) !important;
    }}
    .stButton > button:active {{
        transform: translateY(0) !important;
    }}

    /* ── Sidebar select ── */
    .sidebar-model-badge {{
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: .08em;
        text-transform: uppercase;
        color: {text_sub};
        margin-bottom: 6px;
    }}

    /* ── Divider ── */
    hr {{ border-color: {border}; }}

    /* ── Metrics ── */
    [data-testid="metric-container"] {{
        background: {card};
        border: 1px solid {border};
        border-radius: 12px;
        padding: 14px 18px;
    }}

    /* ── Spinner ── */
    .stSpinner > div > div {{ border-top-color: {accent} !important; }}

    /* ── Progress bar ── */
    .stProgress > div > div > div > div {{
        background: linear-gradient(90deg, #1a56db, #38bdf8) !important;
        border-radius: 10px !important;
    }}

    /* ── Empty state ── */
    .empty-state {{
        text-align: center;
        padding: 48px 24px;
        color: {text_sub};
    }}
    .empty-icon {{ font-size: 3rem; margin-bottom: 12px; }}
    .empty-msg {{ font-size: 0.95rem; }}

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {{
        border: 1.5px dashed {border} !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }}

    /* ── Sidebar info box ── */
    .info-box {{
        background: {"rgba(26,86,219,.08)" if not dark_mode else "rgba(88,166,255,.08)"};
        border: 1px solid {border};
        border-radius: 10px;
        padding: 12px 14px;
        font-size: 0.82rem;
        color: {text_sub};
        margin-top: 12px;
    }}
    </style>
    """, unsafe_allow_html=True)

# ─── Mock NLP Backend ────────────────────────────────────────────────────────

# Medical entity dictionaries used for pattern-based demo NER
DISEASE_KEYWORDS = [
    "diabetes", "chorioamnionitis", "infection", "cancer", "hypertension",
    "sepsis", "pneumonia", "anemia", "obesity", "hepatitis", "lymphoma",
    "asthma", "arthritis", "stroke", "myocardial infarction", "HIV", "AIDS",
    "tuberculosis", "malaria", "COVID", "SARS", "influenza", "cholera",
    "typhoid", "Alzheimer", "Parkinson", "epilepsy", "schizophrenia",
    "depression", "anxiety", "COPD", "fibrosis", "cirrhosis",
]
SYMPTOM_KEYWORDS = [
    "fatigue", "fever", "pain", "headache", "nausea", "vomiting",
    "dizziness", "cough", "shortness of breath", "dyspnea", "edema",
    "bleeding", "inflammation", "rash", "diarrhea", "constipation",
    "tachycardia", "bradycardia", "hypoxia", "leukocytosis",
    "white blood cell", "WBC", "elevated", "increased count",
]
TREATMENT_KEYWORDS = [
    "antibiotic", "insulin", "chemotherapy", "surgery", "therapy",
    "vaccination", "medication", "drug", "treatment", "intervention",
    "metformin", "aspirin", "ibuprofen", "paracetamol", "immunotherapy",
    "radiotherapy", "dialysis", "transplant", "infusion", "corticosteroid",
    "statin", "anticoagulant", "diuretic", "beta-blocker", "ACE inhibitor",
]

SECTION_LABEL_MAP = {
    "objective": "Research Objective",
    "study design": "Study Design",
    "results": "Findings",
    "methods": "Methodology",
    "conclusions": "Conclusions",
    "background": "Background",
}


def _find_entities(text: str) -> dict:
    """Case-insensitive keyword scan → colored entity tags."""
    text_lower = text.lower()
    diseases   = [kw for kw in DISEASE_KEYWORDS   if kw.lower() in text_lower]
    symptoms   = [kw for kw in SYMPTOM_KEYWORDS   if kw.lower() in text_lower]
    treatments = [kw for kw in TREATMENT_KEYWORDS if kw.lower() in text_lower]
    return {
        "disease":   list(dict.fromkeys(diseases)),
        "symptom":   list(dict.fromkeys(symptoms)),
        "treatment": list(dict.fromkeys(treatments)),
    }


def _generate_summary(text: str, label: str) -> str:
    """Build a structured demo summary from the text."""
    words      = text.split()
    word_count = len(words)
    snippet    = " ".join(words[:40]) + ("..." if word_count > 40 else "")
    verdict_map = {
        "YES":   "the evidence strongly supports",
        "NO":    "the evidence does not support",
        "MAYBE": "the evidence is inconclusive regarding",
    }
    verdict_phrase = verdict_map.get(label, "the analysis suggests")
    return (
        f"This medical text contains {word_count} words across multiple clinical contexts. "
        f"Based on the extracted biomedical information, {verdict_phrase} the primary hypothesis. "
        f'The text begins: "{snippet}" '
        f"Key findings include associations between identified entities that warrant further clinical review. "
        f"This summary was generated by the MediText AI NLP pipeline using the selected model."
    )


def analyze_text(text: str, model_name: str = "BioBERT") -> dict:
    """
    Demo inference function.
    In production: load your trained model, run tokenization → inference → decode.
    """
    time.sleep(0.8)  # simulate inference latency

    entities = _find_entities(text)

    # Deterministic-ish classification based on word signals
    yes_signals   = ["significant", "associated", "effective", "confirm", "yes",
                     "positive", "improved", "reduction", "benefit"]
    no_signals    = ["no significant", "not associated", "ineffective", "no evidence",
                     "null", "failed", "worsened"]
    maybe_signals = ["inconclusive", "unclear", "controversial", "limited evidence",
                     "further research", "mixed", "possible"]

    text_lower = text.lower()
    y = sum(text_lower.count(s) for s in yes_signals)
    n = sum(text_lower.count(s) for s in no_signals)
    m = sum(text_lower.count(s) for s in maybe_signals)

    if y >= n and y >= m:
        label      = "YES"
        confidence = round(random.uniform(0.76, 0.97), 2)
    elif n > y and n >= m:
        label      = "NO"
        confidence = round(random.uniform(0.72, 0.94), 2)
    else:
        label      = "MAYBE"
        confidence = round(random.uniform(0.55, 0.80), 2)

    return {
        "classification": label,
        "confidence":     confidence,
        "entities":       entities,
        "summary":        _generate_summary(text, label),
        "model":          model_name,
        "word_count":     len(text.split()),
    }

# ─── Component Renderers ─────────────────────────────────────────────────────

def render_hero():
    st.markdown("""
    <div class="hero-banner">
        <div class="brain-icon">🧠</div>
        <div>
            <p class="hero-title">MediText AI</p>
            <p class="hero-subtitle">
                Intelligent Medical NLP — Classification · NER · Summarization
            </p>
            <span class="hero-badge">Powered by BioBERT</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_classification_card(result: dict):
    label = result["classification"]
    conf  = result["confidence"]
    css_class = {
        "YES":   "verdict-yes",
        "NO":    "verdict-no",
        "MAYBE": "verdict-maybe",
    }.get(label, "verdict-maybe")

    icon = {"YES": "✅", "NO": "❌", "MAYBE": "🔄"}.get(label, "❓")

    st.markdown(f"""
    <div class="card">
        <p class="card-title">📊 Classification</p>
        <div class="{css_class}">
            <div class="verdict-label">{icon} {label}</div>
            <div class="verdict-sub">Clinical Decision Signal</div>
        </div>
        <div class="conf-row">
            <span>Confidence Score</span>
            <span class="conf-pct">{int(conf*100)}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.progress(conf)
    st.caption(f"Model: {result.get('model', 'BioBERT')}  |  Words analysed: {result.get('word_count', '—')}")


def render_ner_card(entities: dict):
    def tag_html(entity: str, css_class: str) -> str:
        return f'<span class="{css_class}">{entity}</span>'

    diseases   = entities.get("disease",   [])
    symptoms   = entities.get("symptom",   [])
    treatments = entities.get("treatment", [])

    def section(title: str, items: list, css: str, emoji: str) -> str:
        if not items:
            placeholder = f'<span style="color:#9ca3af;font-size:.82rem">None detected</span>'
            tags = placeholder
        else:
            tags = " ".join(tag_html(i.title(), css) for i in items)
        return f"""
        <p class="tag-category">{emoji} {title}</p>
        <div class="tag-row">{tags}</div>
        """

    st.markdown(f"""
    <div class="card">
        <p class="card-title">🔬 Extracted Entities</p>
        {section("Diseases", diseases, "tag-disease", "🦠")}
        {section("Symptoms", symptoms, "tag-symptom", "🌡️")}
        {section("Treatments", treatments, "tag-treatment", "💊")}
    </div>
    """, unsafe_allow_html=True)


def render_summary_card(summary: str):
    st.markdown(f"""
    <div class="card">
        <p class="card-title">📝 AI Summary</p>
        <div class="summary-text">{summary}</div>
    </div>
    """, unsafe_allow_html=True)


def render_empty_state():
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">🩺</div>
        <div class="empty-msg">
            Enter or upload a medical text above, then click <strong>Analyze</strong>
            to see classification, entities, and summary.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[str, bool]:
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.markdown("---")

        st.markdown('<p class="sidebar-model-badge">🤖 Model Selection</p>',
                    unsafe_allow_html=True)
        model = st.selectbox(
            label="Choose model",
            options=["BioBERT (Recommended)", "Logistic Regression", "Random Forest", "BiLSTM"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        dark_mode = st.toggle("🌙 Dark Mode", value=False)

        st.markdown("---")
        st.markdown("### 📂 Sample Inputs")
        samples = {
            "Chorioamnionitis Study": (
                "Does histologic chorioamnionitis correspond to clinical chorioamnionitis? "
                "Histologic chorioamnionitis was significantly associated with antibiotic usage "
                "(p=0.0095) and elevated white blood cell count (p=0.018). The presence of one "
                "or more clinical indicators was significantly associated with histologic findings."
            ),
            "Diabetes Treatment": (
                "A randomized trial of insulin vs metformin in type 2 diabetes patients. "
                "Results showed significant reduction in HbA1c with insulin therapy over 12 weeks. "
                "Fatigue and nausea were common symptoms reported. No significant difference in "
                "cardiovascular outcomes was observed between treatment arms."
            ),
            "Inconclusive Study": (
                "The relationship between chronic inflammation and cancer remains unclear. "
                "Limited evidence from retrospective studies suggests a possible association "
                "with elevated WBC counts. Further research is needed to confirm these findings. "
                "Mixed results from clinical trials make firm conclusions difficult."
            ),
        }
        for label, sample_text in samples.items():
            if st.button(f"📄 {label}", use_container_width=True):
                st.session_state["input_text"] = sample_text

        st.markdown("---")
        st.markdown("""
        <div class="info-box">
            <strong>Dataset:</strong> PQA-L (PubMed QA Labelled)<br>
            <strong>Labels:</strong> YES / NO / MAYBE<br>
            <strong>NER:</strong> SpaCy + BioBERT<br>
            <strong>Version:</strong> v1.0.0
        </div>
        """, unsafe_allow_html=True)

    model_name = model.split(" ")[0]  # strip description
    return model_name, dark_mode

# ─── Main App ────────────────────────────────────────────────────────────────

def main():
    # Sidebar first so we know dark_mode before injecting CSS
    model_name, dark_mode = render_sidebar()
    inject_css(dark_mode)

    # Hero
    render_hero()

    # ── Input Section ────────────────────────────────────────────────────────
    st.markdown('<p class="section-label">📥 Input</p>', unsafe_allow_html=True)

    input_col, _ = st.columns([3, 1])
    with input_col:
        # Text area — honours session state sample injection
        default_text = st.session_state.get("input_text", "")
        medical_text = st.text_area(
            label="Medical Text Input",
            value=default_text,
            placeholder=(
                "Paste a medical research question and context here…\n\n"
                "Example: Does this intervention significantly reduce infection rates "
                "in post-operative patients?\n\nContexts from clinical studies..."
            ),
            height=180,
            label_visibility="collapsed",
        )

        # File uploader
        uploaded_file = st.file_uploader(
            "Or upload a file",
            type=["txt", "pdf"],
            label_visibility="visible",
        )
        if uploaded_file is not None:
            if uploaded_file.type == "text/plain":
                medical_text = uploaded_file.read().decode("utf-8")
                st.success(f"✅ Loaded **{uploaded_file.name}** ({len(medical_text.split())} words)")
            else:
                st.warning("PDF parsing requires PyMuPDF. Using demo text instead.")
                medical_text = medical_text or "PDF content would appear here after parsing."

        # Analyze button
        analyze_btn = st.button("🔍 Analyze", use_container_width=True)

    st.markdown("---")

    # ── Output Section ───────────────────────────────────────────────────────
    st.markdown('<p class="section-label">📤 Analysis Results</p>', unsafe_allow_html=True)

    if "result" not in st.session_state:
        st.session_state["result"] = None

    if analyze_btn:
        if not medical_text.strip():
            st.error("⚠️ Please enter some medical text or upload a file before analyzing.")
        else:
            with st.spinner("Running NLP pipeline…"):
                result = analyze_text(medical_text.strip(), model_name=model_name)
            st.session_state["result"] = result
            st.success("✅ Analysis complete!")

    result = st.session_state.get("result")

    if result:
        col1, col2, col3 = st.columns([1, 1.4, 1.6], gap="medium")

        with col1:
            render_classification_card(result)

        with col2:
            render_ner_card(result["entities"])

        with col3:
            render_summary_card(result["summary"])

        # ── Quick Stats ──────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<p class="section-label">📈 Quick Stats</p>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        total_entities = sum(len(v) for v in result["entities"].values())
        m1.metric("Decision", result["classification"])
        m2.metric("Confidence", f"{int(result['confidence']*100)}%")
        m3.metric("Entities Found", total_entities)
        m4.metric("Words Processed", result.get("word_count", "—"))

    else:
        render_empty_state()

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<center style="font-size:.78rem;color:#6b7280;">'
        "MediText AI · Medical NLP Assistant · For research & educational use only · "
        "Not a substitute for professional medical advice"
        "</center>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
