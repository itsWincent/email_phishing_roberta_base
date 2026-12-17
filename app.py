from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ---------------------------------------------------------------------------
# Named Constants
# ---------------------------------------------------------------------------
PIPELINE1_MODEL_ID = "AintNexa/email-phishing-roberta-base"
PIPELINE2_MODEL_ID = "cybersectony/phishing-email-detection-distilbert_v2.4.1"

MAX_TOKEN_LENGTH = 256
DEFAULT_HIGH_THRESHOLD = 0.80
DEFAULT_MEDIUM_THRESHOLD = 0.50

PIPELINE2_LABELS: List[str] = [
    "legitimate_email",
    "phishing_email",
    "legitimate_url",
    "phishing_url",
]
DEFAULT_4WAY_MAP: Dict[int, str] = {idx: name for idx, name in enumerate(PIPELINE2_LABELS)}

# Human-readable labels for the UI while preserving canonical keys for filtering
PRETTY_4WAY_LABELS: Dict[str, str] = {
    "legitimate_email": "Legitimate Email",
    "phishing_email": "Phishing Email",
    "legitimate_url": "Legitimate URL",
    "phishing_url": "Phishing URL",
}

SAMPLE_EMAILS: Dict[str, str] = {
    "Fake Guest Complaint (Phishing Email)": (
        "Guest complaint: urgent reply needed. A guest reported severe cleanliness "
        "issues in room 304 and submitted photos in the attached case portal. "
        "Sign in to your Booking.com Partner Extranet within 12 hours to respond."
    ),
    "Extranet Verification (Phishing Email)": (
        "Verify your extranet account today: Unusual login activity was detected "
        "on your property manager account. Click here to confirm your partner "
        "credentials and prevent listing suspension."
    ),
    "Suspicious Lookalike Link (Phishing URL)": (
        "http://booking-partner-extranet-verify-login.com/auth/session"
    ),
    "Official Booking.com Link (Legitimate URL)": (
        "https://www.booking.com"
    ),
    "Late Check-In Request (Legitimate Email)": (
        "Your guest requested a late check-in around 11:30 PM on Friday due to a "
        "delayed evening flight. Please confirm reception availability for booking #12345."
    ),
}


# ---------------------------------------------------------------------------
# Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Booking.com | Phishing Email & URL Triage",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .header-banner {
            background: linear-gradient(90deg, #003580 0%, #006CE4 100%);
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 1.25rem;
        }
        .header-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: white;
        }
        .header-banner p {
            margin: 0.25rem 0 0 0;
            font-size: 0.95rem;
            color: #E6F0FA;
        }
        .stButton > button[kind="primary"] {
            background-color: #006CE4;
            border-color: #006CE4;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model Loading (Cached for Streamlit Cloud)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Pipeline 1 & Pipeline 2 models from Hugging Face...")
def load_models():
    """Load and cache both Hugging Face sequence classifiers once per session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pipeline 1: Fine-tuned RoBERTa binary phishing classifier
    p1_tokenizer = AutoTokenizer.from_pretrained(PIPELINE1_MODEL_ID)
    p1_model = AutoModelForSequenceClassification.from_pretrained(PIPELINE1_MODEL_ID)
    p1_model.to(device)
    p1_model.eval()

    # Pipeline 2: Fine-tuned DistilBERT 4-way email & URL classifier
    p2_tokenizer = AutoTokenizer.from_pretrained(PIPELINE2_MODEL_ID)
    p2_model = AutoModelForSequenceClassification.from_pretrained(PIPELINE2_MODEL_ID)
    p2_model.to(device)
    p2_model.eval()

    return p1_tokenizer, p1_model, p2_tokenizer, p2_model, device


# ---------------------------------------------------------------------------
# Inference & Triage Logic
# ---------------------------------------------------------------------------
def normalize_4way_label(val: object) -> Optional[str]:
    """Normalize a raw id2label entry into a canonical 4-way label name."""
    s = str(val).strip().lower().replace("website ", "").replace(" ", "_")
    return s if s in PIPELINE2_LABELS else None


def resolve_p2_label(pred_id: int, id2label: dict) -> str:
    """Resolve Pipeline 2 class ID using config.id2label or default 4-way mapping."""
    raw = id2label.get(pred_id, id2label.get(str(pred_id), ""))
    normalized = normalize_4way_label(raw)
    if normalized is not None:
        return normalized
    return DEFAULT_4WAY_MAP.get(pred_id, f"unknown_{pred_id}")


def assign_risk_and_action(
    phishing_score: float,
    high_thresh: float,
    med_thresh: float,
) -> Tuple[str, str, str]:
    """Map phishing probability to predicted label, risk level, and analyst action."""
    if phishing_score >= high_thresh:
        return "Phishing", "High", "Block link and alert the partner"
    if phishing_score >= med_thresh:
        return "Phishing", "Medium", "Review manually"
    return "Legitimate", "Low", "No action"


def predict_single_item(
    text_input: str,
    p1_tokenizer,
    p1_model,
    p2_tokenizer,
    p2_model,
    device: torch.device,
    high_thresh: float,
    med_thresh: float,
) -> Dict[str, object]:
    """Run Pipeline 1 (binary) and Pipeline 2 (4-way) on a single email or URL."""
    with torch.inference_mode():
        # Pipeline 1: Binary phishing probability
        p1_enc = p1_tokenizer(
            text_input,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        ).to(device)
        p1_logits = p1_model(**p1_enc).logits
        p1_probs = torch.softmax(p1_logits.float(), dim=-1)
        phishing_score = float(p1_probs[0, 1].cpu().item())

        # Pipeline 2: 4-way email & URL classification
        p2_enc = p2_tokenizer(
            text_input,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        ).to(device)
        p2_logits = p2_model(**p2_enc).logits
        p2_probs = torch.softmax(p2_logits.float(), dim=-1)
        p2_conf_t, p2_id_t = torch.max(p2_probs, dim=-1)
        p2_id2label = getattr(p2_model.config, "id2label", {})
        canonical_4way = resolve_p2_label(int(p2_id_t.cpu().item()), p2_id2label)
        p2_label = PRETTY_4WAY_LABELS.get(canonical_4way, canonical_4way)
        p2_conf = float(p2_conf_t.cpu().item())

    pred_label, risk_level, action = assign_risk_and_action(
        phishing_score, high_thresh, med_thresh
    )
    preview = text_input.replace("\n", " ").strip()
    preview = (preview[:75] + "...") if len(preview) > 75 else preview

    return {
        "Content (subject / URL)": preview,
        "Phishing score": round(phishing_score, 4),
        "Risk level": risk_level,
        "Predicted label": pred_label,
        "4-Way class": p2_label,
        "4-Way confidence": round(p2_conf, 4),
        "Suggested action": action,
    }


def run_triage_batch(
    items: List[str],
    p1_tokenizer,
    p1_model,
    p2_tokenizer,
    p2_model,
    device: torch.device,
    high_thresh: float,
    med_thresh: float,
) -> pd.DataFrame:
    """Analyze a list of emails/URLs and return a ranked triage DataFrame."""
    rows: List[Dict[str, object]] = []
    progress = st.progress(0, text="Analyzing items...") if len(items) > 1 else None

    for idx, text in enumerate(items):
        clean_text = str(text).strip()
        if not clean_text:
            continue
        rows.append(
            predict_single_item(
                clean_text,
                p1_tokenizer,
                p1_model,
                p2_tokenizer,
                p2_model,
                device,
                high_thresh,
                med_thresh,
            )
        )
        if progress is not None:
            progress.progress((idx + 1) / len(items), text=f"Analyzed {idx + 1}/{len(items)} items")

    if progress is not None:
        progress.empty()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values(by="Phishing score", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def style_risk_badge(val: str) -> str:
    """Apply subtle color-coding to Risk level cells in the triage table."""
    colors = {
        "High": "background-color: #FEE2E2; color: #991B1B; font-weight: 600;",
        "Medium": "background-color: #FEF3C7; color: #92400E; font-weight: 600;",
        "Low": "background-color: #DCFCE7; color: #166534; font-weight: 600;",
    }
    return colors.get(val, "")


def render_results_section(results_df: pd.DataFrame) -> None:
    """Render KPI metric cards, filters, ranked triage table, and CSV download."""
    total = len(results_df)
    high_cnt = int((results_df["Risk level"] == "High").sum())
    med_cnt = int((results_df["Risk level"] == "Medium").sum())
    low_cnt = int((results_df["Risk level"] == "Low").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Analyzed", total)
    c2.metric("High Risk", high_cnt)
    c3.metric("Medium Risk", med_cnt)
    c4.metric("Low Risk", low_cnt)

    st.subheader("Ranked Triage Results")
    f1, f2 = st.columns(2)
    risk_filter = f1.multiselect(
        "Filter by Risk Level",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    pretty_options = list(PRETTY_4WAY_LABELS.values())
    class_filter = f2.multiselect(
        "Filter by 4-Way Classification",
        options=pretty_options,
        default=pretty_options,
    )

    filtered_df = results_df[
        results_df["Risk level"].isin(risk_filter)
        & results_df["4-Way class"].isin(class_filter)
    ]

    styled_df = filtered_df.style.map(style_risk_badge, subset=["Risk level"])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Triage Results (CSV)",
        data=csv_bytes,
        file_name="booking_phishing_triage_results.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(
        """
        <div class="header-banner">
            <h1>🛡️ Booking.com Security | Phishing Email & URL Triage Dashboard</h1>
            <p>AI-assisted English email triage & 4-way email/URL classification for hotel partner security teams</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: Model metadata & analyst thresholds
    with st.sidebar:
        st.header("Active Pipelines")
        st.info(
            f"**Pipeline 1 (Binary Phishing Classifier):**\n`{PIPELINE1_MODEL_ID}`\n\n"
            f"**Pipeline 2 (4-Way Email/URL Classifier):**\n`{PIPELINE2_MODEL_ID}`"
        )

        st.header("Risk Thresholds")
        high_thresh = st.slider(
            "High Risk Threshold",
            min_value=0.50,
            max_value=0.95,
            value=DEFAULT_HIGH_THRESHOLD,
            step=0.05,
        )
        med_thresh = st.slider(
            "Medium Risk Threshold",
            min_value=0.20,
            max_value=high_thresh,
            value=min(DEFAULT_MEDIUM_THRESHOLD, high_thresh),
            step=0.05,
        )

    # Load models safely
    try:
        p1_tokenizer, p1_model, p2_tokenizer, p2_model, device = load_models()
    except Exception as exc:
        st.error(f"Failed to load Hugging Face models: {exc}")
        st.stop()

    # Keep triage results across UI interactions
    if "triage_results" not in st.session_state:
        st.session_state["triage_results"] = None

    tab_single, tab_batch = st.tabs(["Single Email / URL", "Batch CSV Upload"])

    with tab_single:
        preset_choice = st.selectbox(
            "Load a realistic Booking.com test case (optional):",
            options=["Custom input"] + list(SAMPLE_EMAILS.keys()),
        )
        default_text = "" if preset_choice == "Custom input" else SAMPLE_EMAILS[preset_choice]

        text_input = st.text_area(
            "Paste Email Content or URL:",
            value=default_text,
            height=160,
            placeholder="Paste a reported English email or suspicious URL here...",
        )

        if st.button("Analyze Item", type="primary"):
            if not text_input.strip():
                st.warning("Please enter an email or URL before running analysis.")
            else:
                try:
                    with st.spinner("Running Pipeline 1 & Pipeline 2..."):
                        st.session_state["triage_results"] = run_triage_batch(
                            [text_input],
                            p1_tokenizer,
                            p1_model,
                            p2_tokenizer,
                            p2_model,
                            device,
                            high_thresh,
                            med_thresh,
                        )
                except Exception as exc:
                    st.error(f"Error analyzing input: {exc}")

    with tab_batch:
        uploaded_file = st.file_uploader(
            "Upload a CSV file containing reported emails or URLs:",
            type=["csv"],
        )
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                if batch_df.empty:
                    st.warning("The uploaded CSV file is empty.")
                else:
                    candidate_cols = list(batch_df.columns)
                    default_col_idx = next(
                        (
                            i
                            for i, c in enumerate(candidate_cols)
                            if c.lower() in {"email text", "email_text", "text", "body", "content", "url"}
                        ),
                        0,
                    )
                    text_col = st.selectbox(
                        "Select the column containing email or URL text:",
                        options=candidate_cols,
                        index=default_col_idx,
                    )
                    max_rows = st.number_input(
                        "Max items to analyze in this batch:",
                        min_value=1,
                        max_value=min(200, len(batch_df)),
                        value=min(25, len(batch_df)),
                    )

                    if st.button("Analyze Batch CSV", type="primary"):
                        items_list = batch_df[text_col].dropna().astype(str).tolist()[: int(max_rows)]
                        st.session_state["triage_results"] = run_triage_batch(
                            items_list,
                            p1_tokenizer,
                            p1_model,
                            p2_tokenizer,
                            p2_model,
                            device,
                            high_thresh,
                            med_thresh,
                        )
            except Exception as exc:
                st.error(f"Could not read uploaded CSV: {exc}")

    if st.session_state["triage_results"] is not None and not st.session_state["triage_results"].empty:
        st.divider()
        render_results_section(st.session_state["triage_results"])


if __name__ == "__main__":
    main()