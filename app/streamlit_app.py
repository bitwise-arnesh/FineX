import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    precision_score,
    recall_score,
    confusion_matrix,
    roc_auc_score,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.risk_decision import analyze_transaction


# ============================================================
# HUGGING FACE CONFIGURATION
# ============================================================
#
# FineX deployment:
#
# GitHub:
#   bitwise-arnesh/FineX
#
# Streamlit entry point:
#   app/streamlit_app.py
#
# Large data artifacts should NOT be required to live inside
# the GitHub repository.
#
# Put final_test_predictions.csv on Hugging Face and point
# this URL to the RAW file.
#
# Example:
#
# https://huggingface.co/datasets/YOUR_USERNAME/YOUR_DATASET/
# resolve/main/final_test_predictions.csv
#
# IMPORTANT:
# Replace ONLY the URL below with your actual Hugging Face
# raw file URL.
# ============================================================

HUGGINGFACE_RAW_BASE_URL = (
    "https://huggingface.co/datasets/arneshbera/FineX-storage/"
    "resolve/main"
)
HF_TEST_PREDICTIONS_URL = (
    "https://huggingface.co/datasets/arneshbera/FineX-storage/"
    "resolve/main/final_test_predictions.csv"
)

# ============================================================
# LOCAL FALLBACK PATH
# ============================================================
#
# This allows the application to continue working locally if
# final_test_predictions.csv is present in the normal project
# structure.
#
# Streamlit Cloud will use the Hugging Face URL above.
# ============================================================

LOCAL_TEST_PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_test_predictions.csv"
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="FineX | AI Risk Manager",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# STYLE
# ============================================================

st.html(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --ink: #111827;
    --ink-2: #1e293b;
    --muted: #64748b;
    --faint: #94a3b8;
    --line: #e7eaf0;
    --soft: #f8fafc;

    --accent: #ff4d4f;
    --accent-dark: #eb3f42;

    --green: #10a875;
    --green-bg: #effcf7;

    --yellow: #d88b00;
    --yellow-bg: #fff9eb;

    --red: #df3e45;
    --red-bg: #fff2f3;
}

html,
body,
[class*="css"] {
    font-family: "DM Sans", sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 92% 0%,
            rgba(255, 77, 79, 0.045),
            transparent 24%
        ),
        linear-gradient(
            180deg,
            #ffffff 0%,
            #fafbfd 55%,
            #ffffff 100%
        );

    color: var(--ink);
}

.block-container {
    max-width: 1240px !important;
    padding-top: 1.25rem !important;
    padding-bottom: 1.5rem !important;
}

#MainMenu,
footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}

h1,
h2,
h3,
h4 {
    font-family: "Space Grotesk", sans-serif !important;
    color: var(--ink) !important;
}


/* =========================================================
   BUTTONS
   ========================================================= */

.stButton > button {
    min-height: 50px !important;

    border-radius: 12px !important;

    border: 0 !important;

    font-family: "DM Sans", sans-serif !important;

    font-size: 14px !important;

    font-weight: 700 !important;

    transition:
        transform .18s ease,
        box-shadow .18s ease,
        background .18s ease !important;
}

.stButton > button:hover {
    transform: translateY(-2px);

    box-shadow:
        0 12px 26px rgba(255, 77, 79, .18);
}

.stButton > button:active {
    transform: translateY(0);
}

.stButton > button[kind="primary"] {
    background:
        linear-gradient(
            135deg,
            #ff5a5d 0%,
            #f04447 100%
        ) !important;

    color: #ffffff !important;
}


/* =========================================================
   INPUTS
   ========================================================= */

.stTextInput > div > div > input {
    height: 50px !important;

    border-radius: 12px !important;

    border: 1px solid #dfe4eb !important;

    background: #ffffff !important;

    color: #111827 !important;

    font-size: 14px !important;

    padding: 0 15px !important;

    box-shadow:
        0 2px 9px rgba(15, 23, 42, .025);

    transition:
        border-color .2s ease,
        box-shadow .2s ease !important;
}

.stTextInput > div > div > input:focus {
    border-color:
        rgba(255, 77, 79, .55) !important;

    box-shadow:
        0 0 0 4px rgba(255, 77, 79, .075) !important;
}


/* =========================================================
   NAVIGATION
   ========================================================= */

div[role="radiogroup"] {
    display: flex !important;

    gap: 4px !important;

    width: fit-content !important;

    padding: 5px !important;

    border: 1px solid #e7eaf0 !important;

    border-radius: 13px !important;

    background: #f8fafc !important;

    box-shadow:
        0 5px 18px rgba(15, 23, 42, .025);
}

div[role="radiogroup"] label {
    padding: 8px 14px !important;

    border-radius: 9px !important;

    transition: all .18s ease !important;
}

div[role="radiogroup"] label:hover {
    background: #ffffff !important;
}


/* =========================================================
   METRICS
   ========================================================= */

[data-testid="stMetric"] {
    background: #ffffff !important;

    border: 1px solid var(--line) !important;

    border-radius: 15px !important;

    padding: 16px 18px !important;

    box-shadow:
        0 5px 18px rgba(15, 23, 42, .035);

    transition:
        transform .2s ease,
        box-shadow .2s ease !important;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);

    box-shadow:
        0 10px 25px rgba(15, 23, 42, .06);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;

    font-size: 11px !important;

    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: var(--ink) !important;

    font-family:
        "Space Grotesk",
        sans-serif !important;

    font-size: 25px !important;
}


/* =========================================================
   ALERTS
   ========================================================= */

.stAlert {
    border-radius: 12px !important;
}


/* =========================================================
   SLIDER
   ========================================================= */

.stSlider [data-baseweb="slider"] div {
    border-radius: 999px !important;
}


/* =========================================================
   EXPANDER
   ========================================================= */

[data-testid="stExpander"] {
    border-radius: 13px !important;

    border-color: #e7eaf0 !important;

    background: #ffffff !important;
}


/* =========================================================
   ANIMATIONS
   ========================================================= */

@keyframes fadeUp {

    from {
        opacity: 0;

        transform:
            translateY(9px);
    }

    to {
        opacity: 1;

        transform:
            translateY(0);
    }
}


@keyframes scaleIn {

    from {
        opacity: 0;

        transform:
            scale(.96);
    }

    to {
        opacity: 1;

        transform:
            scale(1);
    }
}


@keyframes softPulse {

    0% {
        transform:
            scale(1);

        opacity: .65;
    }

    50% {
        transform:
            scale(1.15);

        opacity: 1;
    }

    100% {
        transform:
            scale(1);

        opacity: .65;
    }
}


.fade-up {
    animation:
        fadeUp .45s ease both;
}

.scale-in {
    animation:
        scaleIn .4s ease both;
}


/* =========================================================
   FINEX RESULT CARDS
   ========================================================= */

.result-card {
    background: #ffffff;

    border: 1px solid #e7eaf0;

    border-radius: 16px;

    box-shadow:
        0 7px 24px rgba(15, 23, 42, .035);
}

.risk-number {
    font-family:
        "Space Grotesk",
        sans-serif;

    font-size: 42px;

    font-weight: 700;

    line-height: 1;

    letter-spacing: -1.5px;
}

.section-kicker {
    color: #e33d43;

    font-size: 10px;

    font-weight: 800;

    letter-spacing: .15em;

    text-transform: uppercase;
}


/* =========================================================
   MOBILE
   ========================================================= */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    div[role="radiogroup"] {
        width: 100% !important;

        overflow-x: auto !important;
    }

}

</style>
"""
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data(
    ttl=3600,
    show_spinner=False,
)
def load_test_predictions():
    """
    Load the final held-out prediction dataset.

    Priority:
        1. Hugging Face raw URL
        2. Local project file

    The returned dataframe is cached by Streamlit so the
    application does not repeatedly download the file during
    interaction.
    """

    required_columns = [
        "TransactionID",
        "isFraud",
        "fraud_probability",
        "TransactionAmt",
    ]

    errors = []

    # --------------------------------------------------------
    # 1. HUGGING FACE
    # --------------------------------------------------------

    if (
        HF_TEST_PREDICTIONS_URL
        and "YOUR_USERNAME" not in HF_TEST_PREDICTIONS_URL
        and "YOUR_DATASET" not in HF_TEST_PREDICTIONS_URL
    ):

        try:

            predictions_df = pd.read_csv(
                HF_TEST_PREDICTIONS_URL
            )

            missing_columns = [
                column
                for column in required_columns
                if column not in predictions_df.columns
            ]

            if missing_columns:

                raise ValueError(
                    "Hugging Face final_test_predictions.csv "
                    f"is missing required columns: "
                    f"{missing_columns}"
                )

            predictions_df = predictions_df.copy()

            predictions_df["isFraud"] = (
                pd.to_numeric(
                    predictions_df["isFraud"],
                    errors="raise",
                )
                .astype(int)
            )

            predictions_df["fraud_probability"] = (
                pd.to_numeric(
                    predictions_df["fraud_probability"],
                    errors="raise",
                )
                .astype(float)
                .clip(0.0, 1.0)
            )

            predictions_df["TransactionAmt"] = (
                pd.to_numeric(
                    predictions_df["TransactionAmt"],
                    errors="raise",
                )
                .astype(float)
            )

            return predictions_df

        except Exception as error:

            errors.append(
                f"Hugging Face: {error}"
            )

    # --------------------------------------------------------
    # 2. LOCAL FALLBACK
    # --------------------------------------------------------

    if LOCAL_TEST_PREDICTIONS_PATH.exists():

        try:

            predictions_df = pd.read_csv(
                LOCAL_TEST_PREDICTIONS_PATH
            )

            missing_columns = [
                column
                for column in required_columns
                if column not in predictions_df.columns
            ]

            if missing_columns:

                raise ValueError(
                    "Local final_test_predictions.csv "
                    f"is missing required columns: "
                    f"{missing_columns}"
                )

            predictions_df = predictions_df.copy()

            predictions_df["isFraud"] = (
                pd.to_numeric(
                    predictions_df["isFraud"],
                    errors="raise",
                )
                .astype(int)
            )

            predictions_df["fraud_probability"] = (
                pd.to_numeric(
                    predictions_df["fraud_probability"],
                    errors="raise",
                )
                .astype(float)
                .clip(0.0, 1.0)
            )

            predictions_df["TransactionAmt"] = (
                pd.to_numeric(
                    predictions_df["TransactionAmt"],
                    errors="raise",
                )
                .astype(float)
            )

            return predictions_df

        except Exception as error:

            errors.append(
                f"Local file: {error}"
            )

    raise FileNotFoundError(
        "FineX could not load final_test_predictions.csv.\n\n"
        + "\n".join(errors)
    )


def get_test_predictions():
    """
    Safe wrapper around the cached prediction loader.
    """

    try:

        return load_test_predictions()

    except Exception as error:

        st.error(
            "FineX could not load the held-out test predictions."
        )

        st.exception(error)

        st.stop()


def render_section_header(
    kicker,
    title,
    description,
):
    """
    Render a consistent FineX section heading.
    """

    st.html(
        f"""
        <div
            class="fade-up"
            style="
                margin-top:24px;
                margin-bottom:20px;
            "
        >

            <div class="section-kicker">
                {kicker}
            </div>

            <div
                style="
                    font-family:'Space Grotesk',sans-serif;
                    color:#111827;
                    font-size:34px;
                    line-height:1.05;
                    font-weight:700;
                    letter-spacing:-1.3px;
                "
            >
                {title}
            </div>

            <div
                style="
                    margin-top:7px;
                    color:#64748b;
                    font-size:14px;
                "
            >
                {description}
            </div>

        </div>
        """
    )


# ============================================================
# HERO
# ============================================================

st.html(
    """
<div
    class="fade-up"
    style="
        position:relative;
        overflow:hidden;

        margin-bottom:20px;

        padding:
            28px 36px 30px 36px;

        border:
            1px solid #e7eaf0;

        border-radius:
            22px;

        background:
            radial-gradient(
                circle at 94% 5%,
                rgba(255,77,79,.085),
                transparent 25%
            ),
            radial-gradient(
                circle at 78% 110%,
                rgba(255,77,79,.035),
                transparent 25%
            ),
            #ffffff;

        box-shadow:
            0 14px 42px rgba(15,23,42,.045);
    "
>

    <div
        style="
            display:inline-flex;
            align-items:center;
            gap:7px;

            padding:
                6px 11px;

            border-radius:
                999px;

            border:
                1px solid rgba(16,168,117,.18);

            background:
                #effcf7;

            color:
                #087f57;

            font-size:
                10px;

            font-weight:
                800;

            letter-spacing:
                .12em;

            text-transform:
                uppercase;
        "
    >

        <span
            style="
                width:7px;
                height:7px;

                border-radius:
                    50%;

                background:
                    #10a875;

                animation:
                    softPulse 2s infinite;
            "
        ></span>

        AI RISK INTELLIGENCE

    </div>


    <div
        style="
            margin-top:17px;

            font-family:
                'Space Grotesk',
                sans-serif;

            font-size:66px;

            line-height:.9;

            font-weight:700;

            letter-spacing:-4px;

            color:#111827;
        "
    >
        FineX
    </div>


    <div
        style="
            margin-top:15px;

            font-family:
                'Space Grotesk',
                sans-serif;

            font-size:16px;

            font-weight:700;

            letter-spacing:4.5px;

            color:#172033;
        "
    >
        SEE THE UNSEEN.
    </div>


    <div
        style="
            max-width:790px;

            margin-top:10px;

            color:#64748b;

            font-size:14px;

            line-height:1.6;
        "
    >

        Detect the signals others miss.

        <strong
            style="
                color:#1e293b;
            "
        >
            Understand hidden transaction risk
        </strong>

        and turn machine intelligence into
        confident, business-aware decisions.

    </div>

</div>
"""
)


# ============================================================
# WORKSPACE
# ============================================================

st.html(
    """
<div
    style="
        margin-bottom:7px;

        color:#94a3b8;

        font-size:10px;

        font-weight:800;

        letter-spacing:.15em;

        text-transform:uppercase;
    "
>
    WORKSPACE
</div>
"""
)


page = st.radio(
    "Workspace",
    [
        "Transaction Analyzer",
        "Policy Simulator",
        "Model Performance",
    ],
    horizontal=True,
    label_visibility="collapsed",
)


# ============================================================
# SHARED OPERATING THRESHOLD
# ============================================================
#
# IMPORTANT STREAMLIT FIX
#
# Do NOT use:
#
#     value=st.session_state["operating_threshold"]
#     key="operating_threshold"
#
# together on the same widget.
#
# The widget owns its value through the key.
# ============================================================

if "operating_threshold" not in st.session_state:
    st.session_state["operating_threshold"] = 0.50


# ============================================================
# TRANSACTION ANALYZER
# ============================================================

if page == "Transaction Analyzer":

    render_section_header(
        "LIVE DECISION ENGINE",
        "Transaction Intelligence",
        "Analyze a transaction and receive an immediate fraud-risk decision.",
    )


    # ========================================================
    # OPERATING POLICY
    # ========================================================

    policy_col1, policy_col2 = st.columns(
        [3.2, 1.8],
        gap="medium",
    )


    with policy_col1:

        operating_threshold = st.slider(
            "Operating Threshold",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="operating_threshold",
            help=(
                "Fraud probability at or above this threshold "
                "is treated as HIGH risk and BLOCKED."
            ),
        )


    with policy_col2:

        verify_threshold = (
            operating_threshold * 0.50
        )

        st.html(
            f"""
            <div
                style="
                    margin-top:28px;

                    padding:
                        11px 14px;

                    border:
                        1px solid #e7eaf0;

                    border-radius:
                        11px;

                    background:
                        #f8fafc;

                    color:
                        #64748b;

                    font-size:
                        11px;

                    line-height:
                        1.5;
                "
            >

                <strong
                    style="
                        color:#334155;
                    "
                >
                    Current policy
                </strong>

                <br>

                VERIFY ≥ {verify_threshold:.2f}

                &nbsp;·&nbsp;

                BLOCK ≥ {operating_threshold:.2f}

            </div>
            """
        )


    # ========================================================
    # TRANSACTION INPUT
    # ========================================================

    input_col, button_col = st.columns(
        [4.7, 1.3],
        gap="medium",
    )


    with input_col:

        transaction_id = st.text_input(
            "Transaction ID",
            placeholder=(
                "Enter Transaction ID  •  "
                "Example: 2987000"
            ),
        )


    with button_col:

        st.markdown(
            "<div style='height:28px'></div>",
            unsafe_allow_html=True,
        )

        analyze = st.button(
            "Analyze →",
            type="primary",
            use_container_width=True,
        )


    # ========================================================
    # ANALYSIS
    # ========================================================

    if analyze:

        if not transaction_id.strip():

            st.warning(
                "Please enter a Transaction ID."
            )

        else:

            try:

                clean_transaction_id = int(
                    transaction_id.strip()
                )

                if clean_transaction_id < 0:

                    raise ValueError(
                        "Transaction ID must be a non-negative integer."
                    )


                with st.spinner(
                    "FineX is evaluating transaction signals..."
                ):

                    result = analyze_transaction(
                        clean_transaction_id,
                        operating_threshold=(
                            operating_threshold
                        ),
                    )


                probability = float(
                    result["fraud_probability"]
                )

                probability = min(
                    max(probability, 0.0),
                    1.0,
                )

                risk_level = str(
                    result["risk_level"]
                )

                action = str(
                    result["recommended_action"]
                )


                # ====================================================
                # SUCCESS
                # ====================================================

                st.html(
                    """
                    <div
                        class="fade-up"
                        style="
                            margin-top:20px;

                            padding:
                                11px 15px;

                            border-radius:
                                11px;

                            border:
                                1px solid #ccefe0;

                            background:
                                #effcf7;

                            color:
                                #087f57;

                            font-size:
                                12px;

                            font-weight:
                                600;
                        "
                    >

                        ✓ Analysis complete

                        <span
                            style="
                                color:#6b8f82;
                                margin-left:6px;
                            "
                        >
                            FineX decision engine has
                            evaluated this transaction.
                        </span>

                    </div>
                    """
                )


                # ====================================================
                # TOP METRICS
                # ====================================================

                st.html(
                    "<div style='height:16px'></div>"
                )


                col1, col2, col3, col4 = st.columns(
                    4,
                    gap="medium",
                )


                with col1:

                    st.metric(
                        "Fraud Probability",
                        f"{probability * 100:.2f}%",
                    )


                with col2:

                    st.metric(
                        "Risk Level",
                        risk_level,
                    )


                with col3:

                    st.metric(
                        "Recommended Action",
                        action,
                    )


                with col4:

                    if risk_level == "LOW":

                        status = "LOW RISK"

                    elif risk_level == "MEDIUM":

                        status = "REVIEW"

                    else:

                        status = "HIGH RISK"


                    st.metric(
                        "Risk Status",
                        status,
                    )


                # ====================================================
                # RISK SCORE CARD
                # ====================================================

                if risk_level == "LOW":

                    score_color = "#10a875"
                    score_bg = "#effcf7"
                    risk_text = "LOW EXPOSURE"

                elif risk_level == "MEDIUM":

                    score_color = "#d88b00"
                    score_bg = "#fff9eb"
                    risk_text = "MODERATE EXPOSURE"

                else:

                    score_color = "#df3e45"
                    score_bg = "#fff2f3"
                    risk_text = "HIGH EXPOSURE"


                st.html(
                    f"""
                    <div
                        class="scale-in"
                        style="
                            margin-top:18px;

                            padding:22px;

                            border:
                                1px solid #e7eaf0;

                            border-radius:
                                17px;

                            background:
                                #ffffff;

                            box-shadow:
                                0 8px 28px
                                rgba(15,23,42,.035);
                        "
                    >

                        <div
                            style="
                                display:flex;

                                justify-content:
                                    space-between;

                                align-items:
                                    flex-start;
                            "
                        >

                            <div>

                                <div
                                    style="
                                        color:#94a3b8;

                                        font-size:10px;

                                        font-weight:800;

                                        letter-spacing:.13em;

                                        text-transform:
                                            uppercase;
                                    "
                                >
                                    FRAUD RISK SCORE
                                </div>


                                <div
                                    style="
                                        margin-top:7px;

                                        font-family:
                                            'Space Grotesk',
                                            sans-serif;

                                        font-size:13px;

                                        color:#64748b;
                                    "
                                >
                                    Model-estimated probability
                                    of fraudulent activity
                                </div>

                            </div>


                            <div
                                style="
                                    padding:
                                        7px 11px;

                                    border-radius:
                                        999px;

                                    background:
                                        {score_bg};

                                    color:
                                        {score_color};

                                    font-size:
                                        10px;

                                    font-weight:
                                        800;

                                    letter-spacing:
                                        .08em;
                                "
                            >
                                {risk_text}
                            </div>

                        </div>


                        <div
                            style="
                                display:flex;

                                align-items:
                                    flex-end;

                                gap:12px;

                                margin-top:
                                    18px;
                            "
                        >

                            <div
                                class="risk-number"
                                style="
                                    color:
                                        {score_color};
                                "
                            >
                                {probability * 100:.2f}%
                            </div>

                        </div>


                        <div
                            style="
                                margin-top:17px;

                                height:10px;

                                overflow:hidden;

                                border-radius:
                                    999px;

                                background:
                                    #edf0f4;
                            "
                        >

                            <div
                                style="
                                    width:
                                        {min(max(probability * 100, 0), 100)}%;

                                    height:100%;

                                    border-radius:
                                        999px;

                                    background:
                                        linear-gradient(
                                            90deg,
                                            #ff7779,
                                            #ff4144
                                        );

                                    transition:
                                        width .8s ease;
                                "
                            ></div>

                        </div>


                        <div
                            style="
                                display:flex;

                                justify-content:
                                    space-between;

                                margin-top:7px;

                                color:#a0a9b8;

                                font-size:10px;
                            "
                        >

                            <span>
                                0% · Lower risk
                            </span>

                            <span>
                                100% · Higher risk
                            </span>

                        </div>

                    </div>
                    """
                )


                # ====================================================
                # DECISION CARD
                # ====================================================

                if action == "BLOCK":

                    decision_bg = "#fff2f3"
                    decision_border = "#fecdd3"
                    decision_color = "#be123c"

                    icon = "!"
                    title = "BLOCK TRANSACTION"

                    description = (
                        "Stop the transaction and route it "
                        "for fraud investigation."
                    )

                elif action == "VERIFY":

                    decision_bg = "#fff9eb"
                    decision_border = "#fde68a"
                    decision_color = "#a16207"

                    icon = "?"
                    title = "VERIFY TRANSACTION"

                    description = (
                        "Additional authentication is recommended "
                        "before the transaction proceeds."
                    )

                else:

                    decision_bg = "#effcf7"
                    decision_border = "#bbf7d0"
                    decision_color = "#087f57"

                    icon = "✓"
                    title = "APPROVE TRANSACTION"

                    description = (
                        "The transaction is currently below "
                        "the verification threshold."
                    )


                st.html(
                    f"""
                    <div
                        class="fade-up"
                        style="
                            margin-top:16px;

                            padding:
                                17px 18px;

                            border:
                                1px solid
                                {decision_border};

                            border-radius:
                                15px;

                            background:
                                {decision_bg};
                        "
                    >

                        <div
                            style="
                                display:flex;

                                align-items:
                                    center;

                                gap:14px;
                            "
                        >

                            <div
                                style="
                                    flex:none;

                                    width:42px;
                                    height:42px;

                                    display:flex;

                                    align-items:
                                        center;

                                    justify-content:
                                        center;

                                    border-radius:
                                        12px;

                                    background:
                                        #ffffff;

                                    color:
                                        {decision_color};

                                    font-size:
                                        19px;

                                    font-weight:
                                        800;

                                    box-shadow:
                                        0 3px 10px
                                        rgba(15,23,42,.05);
                                "
                            >
                                {icon}
                            </div>


                            <div
                                style="
                                    flex:1;
                                "
                            >

                                <div
                                    style="
                                        color:
                                            {decision_color};

                                        font-family:
                                            'Space Grotesk',
                                            sans-serif;

                                        font-size:
                                            15px;

                                        font-weight:
                                            700;
                                    "
                                >
                                    {title}
                                </div>


                                <div
                                    style="
                                        margin-top:3px;

                                        color:#64748b;

                                        font-size:
                                            12px;
                                    "
                                >
                                    {description}
                                </div>

                            </div>


                            <div
                                style="
                                    padding:
                                        6px 10px;

                                    border-radius:
                                        999px;

                                    background:
                                        #ffffff;

                                    color:
                                        {decision_color};

                                    font-size:
                                        9px;

                                    font-weight:
                                        800;

                                    letter-spacing:
                                        .08em;
                                "
                            >
                                DECISION
                            </div>

                        </div>

                    </div>
                    """
                )


                # ====================================================
                # EXPLAINABILITY
                # ====================================================

                st.html(
                    """
                    <div style="height:24px"></div>

                    <div
                        style="
                            margin-bottom:5px;

                            font-family:
                                'Space Grotesk',
                                sans-serif;

                            color:#111827;

                            font-size:21px;

                            font-weight:700;
                        "
                    >
                        Why FineX made this decision
                    </div>

                    <div
                        style="
                            margin-bottom:13px;

                            color:#64748b;

                            font-size:12px;
                        "
                    >
                        The strongest signals contributing
                        to the model's assessment.
                    </div>
                    """
                )


                explanations = result.get(
                    "explanations",
                    [],
                )


                if explanations:

                    for index, explanation in enumerate(
                        explanations[:5],
                        start=1,
                    ):

                        feature = str(
                            explanation.get(
                                "feature",
                                "Unknown feature",
                            )
                        )

                        contribution = float(
                            explanation.get(
                                "contribution",
                                0.0,
                            )
                        )


                        if contribution > 0:

                            symbol = "↑"
                            accent = "#df3e45"
                            background = "#fff8f8"
                            direction = "INCREASED RISK"

                        else:

                            symbol = "↓"
                            accent = "#0f9f6a"
                            background = "#f5fdfa"
                            direction = "REDUCED RISK"


                        st.html(
                            f"""
                            <div
                                class="fade-up"
                                style="
                                    display:flex;

                                    align-items:
                                        center;

                                    gap:13px;

                                    margin-bottom:8px;

                                    padding:
                                        13px 15px;

                                    border:
                                        1px solid #e9edf2;

                                    border-radius:
                                        13px;

                                    background:
                                        {background};
                                "
                            >

                                <div
                                    style="
                                        flex:none;

                                        width:34px;
                                        height:34px;

                                        display:flex;

                                        align-items:
                                            center;

                                        justify-content:
                                            center;

                                        border-radius:
                                            9px;

                                        background:
                                            #ffffff;

                                        color:
                                            {accent};

                                        font-size:
                                            16px;

                                        font-weight:
                                            800;

                                        box-shadow:
                                            0 2px 7px
                                            rgba(15,23,42,.035);
                                    "
                                >
                                    {symbol}
                                </div>


                                <div
                                    style="
                                        flex:1;
                                    "
                                >

                                    <div
                                        style="
                                            color:#1e293b;

                                            font-size:
                                                12px;

                                            font-weight:
                                                700;
                                        "
                                    >
                                        {index}. {feature}
                                    </div>


                                    <div
                                        style="
                                            margin-top:3px;

                                            color:#94a3b8;

                                            font-size:
                                                9px;

                                            font-weight:
                                                800;

                                            letter-spacing:
                                                .07em;
                                        "
                                    >
                                        {direction}
                                    </div>

                                </div>


                                <div
                                    style="
                                        color:
                                            {accent};

                                        font-family:
                                            'Space Grotesk',
                                            sans-serif;

                                        font-size:
                                            12px;

                                        font-weight:
                                            700;
                                    "
                                >
                                    {contribution:+.6f}
                                </div>

                            </div>
                            """
                        )

                else:

                    st.info(
                        "No feature-level explanation was available."
                    )


                # ====================================================
                # TRANSACTION DETAILS
                # ====================================================

                with st.expander(
                    "View transaction details"
                ):

                    c1, c2 = st.columns(2)


                    with c1:

                        st.write(
                            "**Transaction ID:** "
                            f"{result.get('transaction_id', clean_transaction_id)}"
                        )

                        st.write(
                            "**Fraud probability:** "
                            f"{probability:.6f}"
                        )

                        st.write(
                            "**Operating threshold:** "
                            f"{operating_threshold:.2f}"
                        )


                    with c2:

                        st.write(
                            "**Risk level:** "
                            f"{risk_level}"
                        )

                        st.write(
                            "**Recommended action:** "
                            f"{action}"
                        )

                        st.write(
                            "**Verify threshold:** "
                            f"{verify_threshold:.2f}"
                        )


            except ValueError as error:

                st.error(
                    str(error)
                )


            except Exception as error:

                st.error(
                    "FineX encountered an unexpected error."
                )

                st.exception(
                    error
                )


# ============================================================
# POLICY SIMULATOR
# ============================================================

elif page == "Policy Simulator":

    render_section_header(
        "DECISION POLICY",
        "Risk Policy Simulator",
        (
            "Explore how the operating threshold changes the "
            "balance between fraud detection and customer friction."
        ),
    )


    # ========================================================
    # LOAD HELD-OUT PREDICTIONS
    # ========================================================

    test_predictions = get_test_predictions()


    # ========================================================
    # DYNAMIC OPERATING THRESHOLD
    # ========================================================

    threshold = st.slider(
        "Operating Threshold",
        min_value=0.05,
        max_value=0.95,
        step=0.01,
        key="operating_threshold",
        help=(
            "Transactions with fraud probability at or above "
            "this threshold are flagged."
        ),
    )


    # ========================================================
    # DYNAMIC POLICY CLASSIFICATION
    # ========================================================

    if threshold < 0.30:

        policy_label = "AGGRESSIVE"
        policy_color = "#df3e45"
        policy_bg = "#fff2f3"

        policy_description = (
            "Lower threshold: more transactions are likely "
            "to be flagged for review."
        )

    elif threshold < 0.60:

        policy_label = "BALANCED"
        policy_color = "#d88b00"
        policy_bg = "#fff9eb"

        policy_description = (
            "Balanced operating point between detection "
            "and customer friction."
        )

    else:

        policy_label = "CONSERVATIVE"
        policy_color = "#087f57"
        policy_bg = "#effcf7"

        policy_description = (
            "Higher threshold: fewer transactions are likely "
            "to be flagged."
        )


    # ========================================================
    # DATA
    # ========================================================

    y_true = test_predictions["isFraud"]

    probabilities = (
        test_predictions["fraud_probability"]
    )

    amounts = (
        test_predictions["TransactionAmt"]
    )


    decisions = (
        probabilities >= threshold
    ).astype(int)


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        decisions,
        labels=[0, 1],
    ).ravel()


    # ========================================================
    # CLASSIFICATION METRICS
    # ========================================================

    precision = precision_score(
        y_true,
        decisions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        decisions,
        zero_division=0,
    )


    total_legitimate = (
        tn + fp
    )


    false_positive_rate = (
        fp / total_legitimate
        if total_legitimate > 0
        else 0.0
    )


    # ========================================================
    # FINANCIAL METRICS
    # ========================================================

    false_positive_mask = (
        (y_true == 0)
        & (decisions == 1)
    )

    false_negative_mask = (
        (y_true == 1)
        & (decisions == 0)
    )

    flagged_mask = (
        decisions == 1
    )


    false_positive_cost = (
        amounts[
            false_positive_mask
        ].sum()
    )

    fraud_amount_missed = (
        amounts[
            false_negative_mask
        ].sum()
    )

    total_flagged_amount = (
        amounts[
            flagged_mask
        ].sum()
    )


    flagged_transactions = int(
        decisions.sum()
    )

    total_transactions = len(
        decisions
    )

    flagged_rate = (
        flagged_transactions
        / total_transactions
        if total_transactions > 0
        else 0.0
    )


    # ========================================================
    # POLICY SUMMARY
    # ========================================================

    st.html(
        f"""
        <div
            class="scale-in"
            style="
                margin-top:5px;

                padding:
                    19px 21px;

                border:
                    1px solid #e7eaf0;

                border-radius:
                    16px;

                background:
                    #ffffff;

                box-shadow:
                    0 6px 22px
                    rgba(15,23,42,.03);
            "
        >

            <div
                style="
                    display:flex;

                    align-items:
                        center;

                    justify-content:
                        space-between;
                "
            >

                <div>

                    <div
                        style="
                            color:#94a3b8;

                            font-size:10px;

                            font-weight:800;

                            letter-spacing:.1em;

                            text-transform:
                                uppercase;
                        "
                    >
                        OPERATING THRESHOLD
                    </div>


                    <div
                        style="
                            margin-top:3px;

                            font-family:
                                'Space Grotesk',
                                sans-serif;

                            color:#111827;

                            font-size:32px;

                            font-weight:700;
                        "
                    >
                        {threshold:.2f}
                    </div>

                </div>


                <div
                    style="
                        text-align:right;
                    "
                >

                    <div
                        style="
                            display:inline-block;

                            padding:
                                7px 11px;

                            border-radius:
                                999px;

                            background:
                                {policy_bg};

                            color:
                                {policy_color};

                            font-size:
                                10px;

                            font-weight:
                                800;

                            letter-spacing:
                                .07em;
                        "
                    >
                        {policy_label}
                    </div>


                    <div
                        style="
                            margin-top:7px;

                            color:#94a3b8;

                            font-size:10px;
                        "
                    >
                        {policy_description}
                    </div>

                </div>

            </div>

        </div>
        """
    )


    # ========================================================
    # LIVE POLICY PERFORMANCE
    # ========================================================

    st.html(
        """
        <div style="height:20px"></div>

        <div
            style="
                margin-bottom:5px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Live policy performance
        </div>

        <div
            style="
                margin-bottom:13px;

                color:#64748b;

                font-size:12px;
            "
        >
            Calculated directly from the held-out test
            prediction distribution.
        </div>
        """
    )


    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )


    with col1:

        st.metric(
            "Precision",
            f"{precision * 100:.2f}%",
        )


    with col2:

        st.metric(
            "Recall",
            f"{recall * 100:.2f}%",
        )


    with col3:

        st.metric(
            "False Positive Rate",
            f"{false_positive_rate * 100:.2f}%",
        )


    # ========================================================
    # OPERATIONAL COUNTS
    # ========================================================

    st.html(
        """
        <div style="height:18px"></div>

        <div
            style="
                margin-bottom:12px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Operational impact
        </div>
        """
    )


    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium",
    )


    with col1:

        st.metric(
            "Flagged Transactions",
            f"{flagged_transactions:,}",
        )


    with col2:

        st.metric(
            "True Positives",
            f"{tp:,}",
        )


    with col3:

        st.metric(
            "False Positives",
            f"{fp:,}",
        )


    with col4:

        st.metric(
            "False Negatives",
            f"{fn:,}",
        )


    # ========================================================
    # FINANCIAL IMPACT
    # ========================================================

    st.html(
        """
        <div style="height:18px"></div>

        <div
            style="
                margin-bottom:12px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Financial impact
        </div>
        """
    )


    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )


    with col1:

        st.metric(
            "False-Positive Cost",
            f"₹{false_positive_cost:,.2f}",
        )


    with col2:

        st.metric(
            "Fraud Amount Missed",
            f"₹{fraud_amount_missed:,.2f}",
        )


    with col3:

        st.metric(
            "Flagged Amount",
            f"₹{total_flagged_amount:,.2f}",
        )


    # ========================================================
    # THRESHOLD EFFECT
    # ========================================================

    st.html(
        f"""
        <div
            style="
                margin-top:18px;

                padding:
                    16px 18px;

                border-radius:
                    14px;

                border:
                    1px solid #e7eaf0;

                background:
                    #ffffff;

                box-shadow:
                    0 5px 18px
                    rgba(15,23,42,.025);
            "
        >

            <div
                style="
                    display:flex;

                    justify-content:
                        space-between;

                    align-items:
                        center;
                "
            >

                <div>

                    <div
                        style="
                            color:#94a3b8;

                            font-size:10px;

                            font-weight:800;

                            letter-spacing:.1em;

                            text-transform:
                                uppercase;
                        "
                    >
                        TRANSACTION FLAG RATE
                    </div>


                    <div
                        style="
                            margin-top:4px;

                            font-family:
                                'Space Grotesk',
                                sans-serif;

                            color:#111827;

                            font-size:24px;

                            font-weight:700;
                        "
                    >
                        {flagged_rate * 100:.2f}%
                    </div>

                </div>


                <div
                    style="
                        text-align:right;

                        color:#64748b;

                        font-size:11px;

                        line-height:1.5;
                    "
                >

                    {flagged_transactions:,}
                    of
                    {total_transactions:,}
                    transactions

                    <br>

                    would be flagged at this threshold

                </div>

            </div>


            <div
                style="
                    margin-top:13px;

                    height:9px;

                    overflow:hidden;

                    border-radius:
                        999px;

                    background:
                        #edf0f4;
                "
            >

                <div
                    style="
                        width:
                            {min(max(flagged_rate * 100, 0), 100)}%;

                        height:100%;

                        border-radius:
                            999px;

                        background:
                            linear-gradient(
                                90deg,
                                #ff7779,
                                #ff4144
                            );

                        transition:
                            width .35s ease;
                    "
                ></div>

            </div>

        </div>
        """
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.html(
        """
        <div style="height:20px"></div>

        <div
            style="
                margin-bottom:12px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Decision distribution
        </div>
        """
    )


    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium",
    )


    with col1:

        st.metric(
            "True Negatives",
            f"{tn:,}",
        )


    with col2:

        st.metric(
            "False Positives",
            f"{fp:,}",
        )


    with col3:

        st.metric(
            "True Positives",
            f"{tp:,}",
        )


    with col4:

        st.metric(
            "False Negatives",
            f"{fn:,}",
        )


    # ========================================================
    # POLICY INTERPRETATION
    # ========================================================

    st.html(
        f"""
        <div
            style="
                margin-top:18px;

                padding:
                    15px 17px;

                border-left:
                    3px solid
                    {policy_color};

                background:
                    {policy_bg};

                border-radius:
                    9px;

                color:#475569;

                font-size:11px;

                line-height:1.6;
            "
        >

            <strong
                style="
                    color:
                        {policy_color};
                "
            >
                Business interpretation:
            </strong>

            At a
            <strong>{threshold:.2f}</strong>
            operating threshold,

            FineX flags
            <strong>{flagged_transactions:,}</strong>
            of
            <strong>{total_transactions:,}</strong>
            held-out transactions.

            The policy produces
            <strong>{recall * 100:.2f}%</strong>
            recall with
            <strong>{false_positive_rate * 100:.2f}%</strong>
            false-positive rate.

            Lowering the threshold generally increases sensitivity
            to suspicious transactions, while increasing the threshold
            generally reduces the number of transactions flagged.

        </div>
        """
    )


    # ========================================================
    # DATA INTEGRITY
    # ========================================================

    st.html(
        """
        <div
            style="
                margin-top:12px;

                padding:
                    13px 15px;

                border-radius:
                    11px;

                background:
                    #f8fafc;

                border:
                    1px solid #e8ebf0;

                color:
                    #64748b;

                font-size:
                    11px;

                line-height:
                    1.55;
            "
        >

            <strong
                style="
                    color:#334155;
                "
            >
                Evaluation integrity
            </strong>

            <br>

            The model predictions remain fixed.

            Only the operating threshold changes.

            This simulator does not retrain the model
            and does not modify the held-out predictions.

        </div>
        """
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

else:

    render_section_header(
        "MODEL EVALUATION",
        "Model Performance",
        (
            "Final FineX performance on the completely held-out "
            "evaluation set."
        ),
    )


    # ========================================================
    # LOAD HELD-OUT PREDICTIONS
    # ========================================================

    try:

        performance_df = get_test_predictions()

        performance_y = (
            performance_df["isFraud"]
        )

        performance_probabilities = (
            performance_df["fraud_probability"]
        )

        performance_amounts = (
            performance_df["TransactionAmt"]
        )


        # ----------------------------------------------------
        # STANDARD 0.50 OPERATING POINT
        # ----------------------------------------------------

        performance_decisions = (
            performance_probabilities >= 0.50
        ).astype(int)


        (
            performance_tn,
            performance_fp,
            performance_fn,
            performance_tp,
        ) = confusion_matrix(
            performance_y,
            performance_decisions,
            labels=[0, 1],
        ).ravel()


        performance_precision = (
            precision_score(
                performance_y,
                performance_decisions,
                zero_division=0,
            )
        )


        performance_recall = (
            recall_score(
                performance_y,
                performance_decisions,
                zero_division=0,
            )
        )


        performance_fpr = (
            performance_fp
            / (
                performance_tn
                + performance_fp
            )
            if (
                performance_tn
                + performance_fp
            ) > 0
            else 0.0
        )


        # ROC-AUC only makes sense when both classes exist.

        if performance_y.nunique() >= 2:

            performance_auc = roc_auc_score(
                performance_y,
                performance_probabilities,
            )

        else:

            performance_auc = float("nan")


    except Exception as error:

        st.error(
            "FineX could not calculate model performance."
        )

        st.exception(error)

        st.stop()


    # ========================================================
    # TOP METRICS
    # ========================================================

    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium",
    )


    with col1:

        if pd.isna(performance_auc):

            auc_display = "N/A"

        else:

            auc_display = (
                f"{performance_auc:.6f}"
            )


        st.metric(
            "ROC-AUC",
            auc_display,
        )


    with col2:

        st.metric(
            "Precision",
            f"{performance_precision * 100:.2f}%",
        )


    with col3:

        st.metric(
            "Recall",
            f"{performance_recall * 100:.2f}%",
        )


    with col4:

        st.metric(
            "False Positive Rate",
            f"{performance_fpr * 100:.2f}%",
        )


    # ========================================================
    # WHAT NUMBERS MEAN
    # ========================================================

    st.html(
        """
        <div style="height:22px"></div>

        <div
            style="
                padding:
                    19px 21px;

                border:
                    1px solid #e7eaf0;

                border-radius:
                    16px;

                background:
                    #ffffff;

                box-shadow:
                    0 6px 22px
                    rgba(15,23,42,.03);
            "
        >

            <div
                style="
                    font-family:
                        'Space Grotesk',
                        sans-serif;

                    font-size:
                        18px;

                    font-weight:
                        700;

                    color:
                        #111827;
                "
            >
                What these numbers mean
            </div>


            <div
                style="
                    margin-top:7px;

                    color:#64748b;

                    font-size:12px;

                    line-height:1.65;
                "
            >

                FineX is designed to identify fraudulent transactions
                while keeping legitimate customers moving through the
                payment flow.

                Precision, recall and false-positive rate are therefore
                considered together rather than in isolation.

            </div>

        </div>


        <div style="height:22px"></div>


        <div
            style="
                margin-bottom:12px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Business impact
        </div>
        """
    )


    # ========================================================
    # BUSINESS IMPACT
    # ========================================================

    false_positive_mask = (
        (performance_y == 0)
        & (performance_decisions == 1)
    )

    false_negative_mask = (
        (performance_y == 1)
        & (performance_decisions == 0)
    )


    false_positive_cost = (
        performance_amounts[
            false_positive_mask
        ].sum()
    )


    fraud_amount_missed = (
        performance_amounts[
            false_negative_mask
        ].sum()
    )


    total_flagged_amount = (
        performance_amounts[
            performance_decisions == 1
        ].sum()
    )


    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )


    with col1:

        st.metric(
            "False-Positive Cost",
            f"₹{false_positive_cost:,.2f}",
        )


    with col2:

        st.metric(
            "Fraud Amount Missed",
            f"₹{fraud_amount_missed:,.2f}",
        )


    with col3:

        st.metric(
            "Flagged Amount",
            f"₹{total_flagged_amount:,.2f}",
        )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.html(
        """
        <div style="height:22px"></div>

        <div
            style="
                margin-bottom:12px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Held-out test decisions
        </div>
        """
    )


    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium",
    )


    with col1:

        st.metric(
            "True Negatives",
            f"{performance_tn:,}",
        )


    with col2:

        st.metric(
            "False Positives",
            f"{performance_fp:,}",
        )


    with col3:

        st.metric(
            "True Positives",
            f"{performance_tp:,}",
        )


    with col4:

        st.metric(
            "False Negatives",
            f"{performance_fn:,}",
        )


    # ========================================================
    # EVALUATION METHODOLOGY
    # ========================================================

    st.html(
        """
        <div style="height:22px"></div>

        <div
            style="
                margin-bottom:12px;

                font-family:
                    'Space Grotesk',
                    sans-serif;

                color:#111827;

                font-size:20px;

                font-weight:700;
            "
        >
            Evaluation methodology
        </div>
        """
    )


    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )


    with col1:

        st.metric(
            "Development Training",
            "70%",
        )


    with col2:

        st.metric(
            "Validation",
            "15%",
        )


    with col3:

        st.metric(
            "Held-out Test",
            "15%",
        )


    st.html(
        """
        <div
            class="fade-up"
            style="
                margin-top:18px;

                padding:
                    16px 18px;

                border-radius:
                    14px;

                border:
                    1px solid #ccefe0;

                background:
                    #effcf7;

                color:
                    #087f57;

                font-size:
                    12px;

                line-height:
                    1.6;
            "
        >

            <strong>
                ✓ Evaluation integrity
            </strong>

            <br>

            The held-out test set was kept untouched during
            model development and threshold selection.

        </div>


        <div
            style="
                margin-top:9px;

                color:#94a3b8;

                font-size:10px;
            "
        >
            Metrics shown are from the final FineX
            held-out test evaluation.
        </div>
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.html(
    """
    <div
        style="
            margin-top:30px;

            padding-top:14px;

            border-top:
                1px solid #edf0f4;

            text-align:center;

            color:#a0a9b8;

            font-size:10px;
        "
    >

        FineX

        <span style="margin:0 6px;">
            •
        </span>

        SEE THE UNSEEN.

        <span style="margin:0 6px;">
            •
        </span>

        Explainable AI Risk Intelligence

    </div>
    """
)
