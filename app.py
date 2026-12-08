from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


# ---------------------------------------------------------------------------
# Named Constants
# ---------------------------------------------------------------------------
PIPELINE1_MODEL_ID = "AintNexa/email-phishing-roberta-base"
PIPELINE2_MODEL_ID = "valhalla/distilbart-mnli-12-3"

MAX_TOKEN_LENGTH = 256
DEFAULT_HIGH_THRESHOLD = 0.80
DEFAULT_MEDIUM_THRESHOLD = 0.50

THREAT_CATEGORIES: List[str] = [
    "credential harvesting or fake account verification",
    "fake guest complaint or reservation dispute",
    "payment fraud or fake invoice",
    "routine hotel booking or guest inquiry",
]

SAMPLE_EMAILS: Dict[str, str] = {
    "Fake Guest Complaint (Phishing)": (
        "Guest complaint: urgent reply needed. A guest reported severe cleanliness "
        "issues in room 304 and submitted photos in the attached case portal. "
        "Sign in to your Booking.com Partner Extranet within 12 hours to respond."
    ),
    "Extranet Verification (Phishing)": (
        "Verify your extranet account today: Unusual login activity was detected "
        "on your property manager account. Click here to confirm your partner "
        "credentials and prevent listing suspension."
    ),
    "Payment Problem (Suspicious)": (
        "Payment problem with your reservation #88412. Your scheduled payout was "
        "held due to an outdated bank IBAN. Update your settlement details immediately."
    ),
    "Late Check-In Request (Legitimate)": (
        "Your guest requested a late check-in around 11:30 PM on Friday due to a "
        "delayed evening flight. Please confirm reception availability for booking #12345."
    ),
}


# ---------------------------------------------------------------------------
# Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Booking.com | Phishing Email Triage",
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
    """Load and cache both Hugging Face pipelines once per server session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_id = 0 if torch.cuda.is_available() else -1

    # Pipeline 1: Fine-tuned RoBERTa binary phishing classifier
    p1_tokenizer = AutoTokenizer.from_pretrained(PIPELINE1_MODEL_ID)
    p1_model = AutoModelForSequenceClassification.from_pretrained(PIPELINE1_MODEL_ID)
    p1_model.to(device)
    p1_model.eval()

    # Pipeline 2: Pretrained DistilBART zero-shot risk-category classifier
    p2_zeroshot = pipeline(
        task="zero-shot-classification",
        model=PIPELINE2_MODEL_ID,
        device=device_id,
    )

    return p1_tokenizer, p1_model, device, p2_zeroshot


# ---------------------------------------------------------------------------
# Inference & Triage Logic
# ---------------------------------------------------------------------------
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


def predict_single_email(
    email_text: str,
    p1_tokenizer,
    p1_model,
    device: torch.device,
    p2_zeroshot,
    high_thresh: float,
    med_thresh: float,
) -> Dict[str, object]:
    """Run Pipeline 1 and Pipeline 2 on a single email string."""
    with torch.inference_mode():
        encoded = p1_tokenizer(
            email_text,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        ).to(device)
        logits = p1_model(**encoded).logits
        probs = torch.softmax(logits.float(), dim=-1)
        phishing_score = float(probs[0, 1].cpu().item())

        zs_out = p2_zeroshot(
            email_text,
            candidate_labels=THREAT_CATEGORIES,
            hypothesis_template="This email is about {}.",
            multi_label=False,
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
        )
        threat_category = str(zs_out["labels"][0])
        category_conf = float(zs_out["scores"][0])

    pred_label, risk_level, action = assign_risk_and_action(
        phishing_score, high_thresh, med_thresh
    )
    preview = email_text.replace("\n", " ").strip()
    preview = (preview[:75] + "...") if len(preview) > 75 else preview

    return {
        "Email (subject / first words)": preview,
        "Phishing score": round(phishing_score, 4),
        "Risk level": risk_level,
        "Predicted label": pred_label,
        "Threat category": threat_category,
        "Category confidence": round(category_conf, 4),
        "Suggested action": action,
    }


def run_triage_batch(
    emails: List[str],
    p1_tokenizer,
    p1_model,
    device: torch.device,
    p2_zeroshot,
    high_thresh: float,
    med_thresh: float,
) -> pd.DataFrame:
    """Analyze a list of emails and return a ranked triage DataFrame."""
    rows: List[Dict[str, object]] = []
    progress = st.progress(0, text="Analyzing emails...") if len(emails) > 1 else None

    for idx, text in enumerate(emails):
        clean_text = str(text).strip()
        if not clean_text:
            continue
        rows.append(
            predict_single_email(
                clean_text,
                p1_tokenizer,
                p1_model,
                device,
                p2_zeroshot,
                high_thresh,
                med_thresh,
            )
        )
        if progress is not None:
            progress.progress((idx + 1) / len(emails), text=f"Analyzed {idx + 1}/{len(emails)} emails")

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
    cat_filter = f2.multiselect(
        "Filter by Threat Category",
        options=THREAT_CATEGORIES,
        default=THREAT_CATEGORIES,
    )

    filtered_df = results_df[
        results_df["Risk level"].isin(risk_filter)
        & results_df["Threat category"].isin(cat_filter)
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
            <h1>🛡️ Booking.com Security | Phishing Email Triage Dashboard</h1>
            <p>AI-assisted English email triage & threat categorization for hotel partner security teams</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: Model metadata & analyst thresholds
    with st.sidebar:
        st.header("Active Pipelines")
        st.info(
            f"**Pipeline 1 (Fine-Tuned Classifier):**\n`{PIPELINE1_MODEL_ID}`\n\n"
            f"**Pipeline 2 (Zero-Shot Tagging):**\n`{PIPELINE2_MODEL_ID}`"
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
        p1_tokenizer, p1_model, device, p2_zeroshot = load_models()
    except Exception as exc:
        st.error(f"Failed to load Hugging Face models: {exc}")
        st.stop()

    # Keep triage results across UI interactions
    if "triage_results" not in st.session_state:
        st.session_state["triage_results"] = None

    tab_single, tab_batch = st.tabs(["Single Email", "Batch CSV Upload"])

    with tab_single:
        preset_choice = st.selectbox(
            "Load a realistic Booking.com test case (optional):",
            options=["Custom input"] + list(SAMPLE_EMAILS.keys()),
        )
        default_text = "" if preset_choice == "Custom input" else SAMPLE_EMAILS[preset_choice]

        email_input = st.text_area(
            "Paste Email Content (Subject & Body):",
            value=default_text,
            height=160,
            placeholder="Paste reported English email here...",
        )

        if st.button("Analyze Email", type="primary"):
            if not email_input.strip():
                st.warning("Please enter an email before running analysis.")
            else:
                try:
                    with st.spinner("Running Pipeline 1 & Pipeline 2..."):
                        st.session_state["triage_results"] = run_triage_batch(
                            [email_input],
                            p1_tokenizer,
                            p1_model,
                            device,
                            p2_zeroshot,
                            high_thresh,
                            med_thresh,
                        )
                except Exception as exc:
                    st.error(f"Error analyzing email: {exc}")

    with tab_batch:
        uploaded_file = st.file_uploader(
            "Upload a CSV file containing reported emails:",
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
                            if c.lower() in {"email text", "email_text", "text", "body", "content"}
                        ),
                        0,
                    )
                    text_col = st.selectbox(
                        "Select the column containing email text:",
                        options=candidate_cols,
                        index=default_col_idx,
                    )
                    max_rows = st.number_input(
                        "Max emails to analyze in this batch:",
                        min_value=1,
                        max_value=min(200, len(batch_df)),
                        value=min(25, len(batch_df)),
                    )

                    if st.button("Analyze Batch CSV", type="primary"):
                        emails_list = batch_df[text_col].dropna().astype(str).tolist()[: int(max_rows)]
                        st.session_state["triage_results"] = run_triage_batch(
                            emails_list,
                            p1_tokenizer,
                            p1_model,
                            device,
                            p2_zeroshot,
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