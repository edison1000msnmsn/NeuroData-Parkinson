import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --color-primary: #2A7F78;
            --color-primary-dark: #1F615D;
            --color-navy: #18324A;
            --color-secondary: #3D6F8E;
            --color-bg: #F7F9FA;
            --color-surface: #FFFFFF;
            --color-text: #24313D;
            --color-muted: #5D6B78;
            --color-border: #D9E2E8;
            --color-danger: #B34A4A;
            --color-warning: #A26A16;
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 14px;
            --space-1: 8px;
            --space-2: 16px;
            --space-3: 24px;
            --space-4: 32px;
        }
        .stApp {
            background: var(--color-bg);
            color: var(--color-text);
                header[data-testid="stHeader"] {
            background: transparent;
        }
        .main .block-container {
            max-width: 820px;
            padding: 24px 32px 48px;
        }
        h1, h2, h3 {
            color: var(--color-text) !important;
            letter-spacing: 0;
        }
        p, li, label, span {
            letter-spacing: 0;
        }
        section[data-testid="stSidebar"] {
            background: #EEF3F6;
            border-right: 1px solid var(--color-border);
        }
        section[data-testid="stSidebar"] > div:first-child {
            background: #EEF3F6;
        }
        section[data-testid="stSidebar"] * {
            color: var(--color-text);
        }
        section[data-testid="stSidebar"] [role="radiogroup"] {
            background: var(--color-surface);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 8px;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            min-height: 36px;
            border-radius: var(--radius-sm);
            padding: 2px 4px;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #E8F2F1;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label p {
            font-weight: 700;
            font-size: .88rem;
            color: var(--color-text) !important;
        }
        div[data-testid="stMetric"] {
            background: var(--color-surface);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(24, 50, 74, .05);
        }
        div[data-testid="stMetric"] *,
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] p {
            color: var(--color-text) !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-size: 1.55rem;
            font-weight: 850;
        }
        div.stButton > button[kind="primary"] {
            background: var(--color-primary) !important;
            border: 1px solid var(--color-primary-dark) !important;
            color: #FFFFFF !important;
            font-weight: 850;
            border-radius: var(--radius-md);
        }
        div.stButton > button[kind="primary"]:hover {
            background: var(--color-primary-dark) !important;
            border-color: var(--color-primary-dark) !important;
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"]:focus {
            box-shadow: 0 0 0 3px rgba(42, 127, 120, .28) !important;
        }
        .clinical-hero {
            background: var(--color-surface);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-lg);
            padding: 28px;
            margin-bottom: 16px;
        }
        .clinical-kicker {
            color: var(--color-primary-dark);
            font-weight: 800;
            font-size: .78rem;
            text-transform: uppercase;
        }
        .clinical-title {
            max-width: 720px;
            margin: 8px 0 10px;
            font-size: clamp(1.8rem, 2.5vw, 2.45rem);
            line-height: 1.12;
            color: var(--color-navy) !important;
            overflow-wrap: anywhere;
        }
        .clinical-copy {
            max-width: 760px;
            color: var(--color-muted);
            font-size: 1.04rem;
            line-height: 1.65;
        }
        .notice {
            border: 1px solid var(--color-warning);
            background: #FFF8ED;
            color: #6F480F;
            border-radius: var(--radius-md);
            padding: 12px 16px;
            margin: 16px 0;
            font-weight: 700;
        }
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 16px;
            margin: 16px 0 24px;
        }
        .metric-card, .capability-card, .stage-card, .finding-card {
            background: var(--color-surface);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 16px;
            box-shadow: 0 1px 2px rgba(24, 50, 74, .04);
        }
        .metric-label {
            color: var(--color-muted);
            font-size: .78rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .metric-value {
            margin-top: 6px;
            font-size: 1.45rem;
            font-weight: 850;
            color: var(--color-navy);
            overflow-wrap: anywhere;
        }
        .stepper {
            display: grid;
            grid-template-columns: repeat(7, minmax(0, 1fr));
            gap: 8px;
            margin: 16px 0 24px;
        }
        .step {
            position: relative;
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            background: var(--color-surface);
            padding: 12px 10px;
            min-height: 72px;
        }
        .step:after {
            content: "";
            position: absolute;
            right: -8px;
            top: 50%;
            width: 8px;
            border-top: 2px solid var(--color-border);
        }
        .step:last-child:after {
            display: none;
        }
        .step-number {
            color: var(--color-primary-dark);
            font-size: .72rem;
            font-weight: 850;
        }
        .step-title {
            margin-top: 4px;
            color: var(--color-text);
            font-weight: 800;
            font-size: .9rem;
        }
        .capability-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
            margin: 12px 0 24px;
        }
        .status-tag {
            display: inline-block;
            border: 1px solid var(--color-border);
            border-radius: 999px;
            padding: 3px 9px;
            font-weight: 800;
            font-size: .75rem;
            color: var(--color-text);
            background: #F3F7F8;
        }
        .status-ok {
            border-color: #B8DCD8;
            background: #EEF8F7;
            color: var(--color-primary-dark);
        }
        .status-warn {
            border-color: #E0C28C;
            background: #FFF8ED;
            color: var(--color-warning);
        }
        .status-danger {
            border-color: #D9A6A6;
            background: #FFF1F1;
            color: var(--color-danger);
        }
        .small-muted {
            color: var(--color-muted);
            font-size: .9rem;
            line-height: 1.55;
        }
        @media (max-width: 900px) {
            .main .block-container {
                padding: 16px;
            }
            .clinical-title,
            .clinical-copy {
                max-width: 680px;
            }
            .metric-strip, .capability-grid {
                grid-template-columns: 1fr 1fr;
            }
            .stepper {
                grid-template-columns: 1fr;
            }
            .step:after {
                display: none;
            }
        }
        @media (max-width: 560px) {
            .metric-strip, .capability-grid {
                grid-template-columns: 1fr;
            }
            .clinical-title,
            .clinical-copy {
                max-width: 100%;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
