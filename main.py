import time
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeClassifier

from ui.components import capability_cards, clinical_notice, findings_table, metric_strip, page_header
from ui.glossary import describe_variable, grouped_existing_columns, unit_for
from ui.theme import apply_theme
from utils.state import FLOW_ORDER, accessible_pages, complete_page, init_state, invalidate_pipeline, reset_flow_from

DATASET_DIR = Path("datasets")
RANDOM_STATE = 1245
MEDICAL_BLUE = "#1f5f8b"
MEDICAL_GREEN = "#1f9d8a"
SOFT_GRAY = "#f4f7fb"
INK = "#1e293b"


st.set_page_config(
    page_title="Parkinson Data Dashboard",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --medical-blue: #155e75;
            --medical-green: #0f9f8f;
            --clinical-red: #e04f5f;
            --sun: #f6a623;
            --paper: #ffffff;
            --soft-gray: #edf4f8;
            --ink: #102033;
            --muted: #52677b;
            --line: #d6e3ec;
        }
        .stApp {
            background:
                linear-gradient(135deg, rgba(15, 159, 143, .10), transparent 32%),
                linear-gradient(315deg, rgba(246, 166, 35, .13), transparent 26%),
                #eef4f7;
            color: var(--ink);
        }
        header[data-testid="stHeader"] {
            background: rgba(238, 244, 247, .92) !important;
            backdrop-filter: blur(10px);
            z-index: 999998 !important;
        }
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"],
        button[data-testid="stSidebarCollapseButton"] {
            display: flex !important;
            visibility: visible !important;
            opacity: 1 !important;
            z-index: 999999 !important;
        }
        [data-testid="stSidebarCollapsedControl"] {
            position: fixed !important;
            top: .75rem !important;
            left: .75rem !important;
            width: 38px !important;
            height: 38px !important;
            align-items: center !important;
            justify-content: center !important;
            background: #ffffff !important;
            border: 1px solid #d6e3ec !important;
            border-radius: 8px !important;
            box-shadow: 0 12px 28px rgba(16, 32, 51, .16) !important;
        }
        [data-testid="stSidebarCollapsedControl"] svg,
        button[data-testid="stSidebarCollapseButton"] svg {
            color: #102033 !important;
            stroke: #102033 !important;
            fill: none !important;
        }
        .main .block-container {
            padding-top: 1.2rem;
            padding-left: 2rem;
            padding-right: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        .fixed-flow-nav,
        .floating-flow-toggle {
            display: none !important;
        }
        .fixed-flow-nav {
            position: fixed;
            left: 0;
            top: 0;
            bottom: 0;
            width: 270px;
            z-index: 99990;
            background: linear-gradient(180deg, #f5f8fb 0%, #eaf1f6 100%);
            border-right: 1px solid #d8e3ec;
            box-shadow: 18px 0 44px rgba(16, 32, 51, .08);
            padding: 1.35rem 1rem;
            overflow-y: auto;
        }
        .fixed-flow-logo {
            display: grid;
            place-items: center;
            width: 56px;
            height: 56px;
            border-radius: 8px;
            background: #ffffff;
            border: 1px solid #dce7ef;
            color: #155e75;
            margin-bottom: .8rem;
            box-shadow: 0 12px 28px rgba(16,32,51,.10);
        }
        .fixed-flow-logo svg {
            width: 31px;
            height: 31px;
            fill: none;
            stroke: currentColor;
            stroke-width: 1.8;
            stroke-linecap: round;
            stroke-linejoin: round;
        }
        .fixed-flow-title {
            color: #102033;
            font-weight: 950;
            line-height: 1.12;
            font-size: 1rem;
            margin-bottom: .25rem;
        }
        .fixed-flow-caption {
            color: #60758a;
            font-size: .78rem;
            font-weight: 750;
            margin-bottom: 1.1rem;
        }
        .fixed-flow-menu {
            display: grid;
            gap: .45rem;
        }
        .fixed-flow-link {
            display: grid;
            grid-template-columns: 28px 1fr;
            align-items: center;
            gap: .5rem;
            min-height: 38px;
            padding: .48rem .55rem;
            border-radius: 8px;
            color: #31465a !important;
            text-decoration: none !important;
            font-size: .85rem;
            font-weight: 850;
            border: 1px solid transparent;
        }
        .fixed-flow-link:hover {
            background: #ffffff;
            border-color: #dce7ef;
        }
        .fixed-flow-link.active {
            background: #102033;
            color: #ffffff !important;
            box-shadow: 0 12px 28px rgba(16,32,51,.18);
        }
        .fixed-flow-step {
            width: 25px;
            height: 25px;
            border-radius: 50%;
            display: grid;
            place-items: center;
            background: #ffffff;
            border: 1px solid #dce7ef;
            color: #155e75;
            font-size: .72rem;
            font-weight: 950;
        }
        .fixed-flow-link.active .fixed-flow-step {
            background: #0f9f8f;
            color: #ffffff;
            border-color: #0f9f8f;
        }
        .fixed-flow-footer {
            margin-top: 1rem;
            color: #60758a;
            font-size: .78rem;
            line-height: 1.4;
        }
        .fixed-flow-toggle,
        .floating-flow-toggle {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-height: 36px;
            border-radius: 8px;
            font-size: .82rem;
            font-weight: 900;
            text-decoration: none !important;
            border: 1px solid #dce7ef;
            background: #ffffff;
            color: #102033 !important;
            box-shadow: 0 12px 28px rgba(16,32,51,.12);
        }
        .fixed-flow-toggle {
            width: 100%;
            margin: .9rem 0 1rem;
        }
        .floating-flow-toggle {
            position: fixed;
            top: .85rem;
            left: .85rem;
            z-index: 999999;
            padding: 0 .85rem;
        }
        .floating-flow-toggle:before,
        .fixed-flow-toggle:before {
            content: "";
            width: 12px;
            height: 12px;
            border-left: 3px solid currentColor;
            border-top: 3px solid currentColor;
            transform: rotate(135deg);
            margin-right: .45rem;
        }
        .fixed-flow-toggle:before {
            transform: rotate(-45deg);
        }
        h1, h2, h3 {
            color: var(--ink) !important;
            letter-spacing: 0;
        }
        p, li, span, label {
            letter-spacing: 0;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f5f8fb 0%, #eaf1f6 100%);
            border-right: 1px solid #d8e3ec;
        }
        section[data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, #f5f8fb 0%, #eaf1f6 100%);
        }
        section[data-testid="stSidebar"] * {
            color: #24364a;
        }
        section[data-testid="stSidebar"] h2 {
            font-size: 1.1rem;
            color: #102033 !important;
        }
        section[data-testid="stSidebar"] .stCaptionContainer p {
            color: #60758a !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] {
            background: #ffffff;
            border: 1px solid #dce7ef;
            border-radius: 8px;
            padding: .6rem;
            box-shadow: 0 14px 30px rgba(16,32,51,.08);
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            min-height: 38px;
            padding: .18rem .25rem;
            border-radius: 8px;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #eef7f6;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label p {
            font-weight: 800;
            color: #31465a !important;
            font-size: .87rem;
        }
        section[data-testid="stSidebar"] div.stButton > button {
            justify-content: flex-start;
            min-height: 40px;
            border-radius: 8px;
            font-weight: 850;
            white-space: normal;
            text-align: left;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
            background: #ffffff !important;
            border: 1px solid #dce7ef !important;
            color: #31465a !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
            background: #eef7f6 !important;
            border-color: #b7d7d2 !important;
            color: #102033 !important;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-top: 4px solid var(--medical-green);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 14px 34px rgba(16, 32, 51, 0.08);
        }
        .hero {
            background: linear-gradient(135deg, #ffffff 0%, #eef8f7 100%);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
            overflow-wrap: anywhere;
        }
        .hero h1 {
            margin: 0 0 .35rem 0;
            font-size: 2.2rem;
            color: var(--ink) !important;
        }
        .hero p {
            margin: 0;
            color: var(--muted) !important;
            font-size: 1.03rem;
        }
        .landing-hero {
            position: relative;
            overflow: hidden;
            background:
                linear-gradient(115deg, #ffffff 0%, #f5fbfb 58%, #e2f5f1 100%);
            border: 1px solid rgba(21, 94, 117, .18);
            border-radius: 8px;
            padding: 2rem;
            box-shadow: 0 24px 60px rgba(16, 32, 51, .12);
            margin-bottom: 1rem;
        }
        .landing-hero:before {
            content: "";
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(rgba(21,94,117,.07) 1px, transparent 1px),
                linear-gradient(90deg, rgba(21,94,117,.07) 1px, transparent 1px);
            background-size: 36px 36px;
            opacity: .42;
        }
        .landing-content {
            position: relative;
            display: grid;
            grid-template-columns: minmax(0, 1.3fr) minmax(280px, .7fr);
            gap: 1.3rem;
            align-items: stretch;
        }
        .hero-badge {
            display: none;
            align-items: center;
            gap: .45rem;
            color: #155e75;
            background: rgba(15, 159, 143, .12);
            border: 1px solid rgba(15, 159, 143, .22);
            border-radius: 999px;
            padding: .42rem .72rem;
            font-size: .76rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .landing-title {
            font-size: clamp(2.2rem, 4vw, 4.2rem);
            line-height: .98;
            max-width: 780px;
            margin: 1rem 0 .9rem 0;
            color: #102033 !important;
        }
        .landing-copy {
            max-width: 760px;
            color: #40566b;
            font-size: 1.08rem;
            margin-bottom: 1.1rem;
        }
        .hero-icon-strip {
            display: flex;
            flex-wrap: wrap;
            gap: .7rem;
            margin-bottom: 1rem;
        }
        .hero-icon-card {
            display: inline-grid;
            grid-template-columns: 34px 1fr;
            align-items: center;
            gap: .55rem;
            background: rgba(255,255,255,.78);
            border: 1px solid rgba(21, 94, 117, .18);
            border-radius: 8px;
            padding: .58rem .72rem;
            box-shadow: 0 10px 24px rgba(16, 32, 51, .08);
        }
        .hero-icon-card img {
            width: 22px;
            height: 22px;
            object-fit: contain;
        }
        .hero-icon-symbol {
            width: 34px;
            height: 34px;
            border-radius: 8px;
            display: grid;
            place-items: center;
            background: rgba(15, 159, 143, .12);
            border: 1px solid rgba(15, 159, 143, .22);
            filter: invert(27%) sepia(65%) saturate(704%) hue-rotate(151deg) brightness(92%) contrast(91%);
        }
        .hero-icon-text {
            color: #102033;
            font-size: .82rem;
            font-weight: 900;
            line-height: 1.15;
        }
        .hero-actions {
            display: flex;
            flex-wrap: wrap;
            gap: .55rem;
        }
        .pill {
            background: #102033;
            color: #ffffff;
            border-radius: 999px;
            padding: .55rem .8rem;
            font-weight: 800;
            font-size: .84rem;
            box-shadow: 0 12px 26px rgba(16, 32, 51, .18);
        }
        .pill.alt {
            background: #ffffff;
            color: #155e75;
            border: 1px solid rgba(21, 94, 117, .22);
        }
        .hero-panel {
            background: rgba(255,255,255,.82);
            border: 1px solid rgba(21, 94, 117, .16);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 18px 38px rgba(16, 32, 51, .10);
        }
        .hero-panel-title {
            font-weight: 900;
            color: #102033;
            margin-bottom: .8rem;
        }
        .signal-row {
            display: grid;
            grid-template-columns: 72px 1fr;
            gap: .75rem;
            align-items: center;
            margin: .72rem 0;
        }
        .signal-label {
            color: #52677b;
            font-size: .78rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .signal-bar {
            height: 12px;
            border-radius: 999px;
            background: #d9e7ef;
            overflow: hidden;
        }
        .signal-bar span {
            display: block;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #0f9f8f, #155e75);
        }
        .hero-mini-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: .65rem;
            margin-top: .9rem;
        }
        .mini-stat {
            background: #f7fbfc;
            border: 1px solid #dce9ef;
            border-radius: 8px;
            padding: .75rem;
        }
        .mini-stat strong {
            display: block;
            font-size: 1.4rem;
            color: #102033;
        }
        .mini-stat span {
            color: #52677b;
            font-size: .78rem;
            font-weight: 700;
        }
        .stage-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(180deg, #ffffff 0%, #f7fbfc 100%);
            border: 1px solid rgba(21, 94, 117, .16);
            border-radius: 8px;
            padding: 1.15rem;
            min-height: 150px;
            box-shadow: 0 16px 34px rgba(16, 32, 51, 0.08);
            margin-bottom: 1rem;
        }
        .stage-card:before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 0;
            height: 5px;
            background: linear-gradient(90deg, #0f9f8f, #f6a623);
        }
        .stage-card .num {
            display: inline-flex;
            color: #ffffff;
            background: #155e75;
            border-radius: 999px;
            padding: .22rem .48rem;
            font-weight: 700;
            font-size: .75rem;
            text-transform: uppercase;
        }
        .stage-icon {
            position: absolute;
            right: 1rem;
            top: .95rem;
            width: 34px;
            height: 34px;
            border-radius: 8px;
            display: grid;
            place-items: center;
            background: rgba(15, 159, 143, .11);
            color: #155e75;
            font-size: .78rem;
            font-weight: 950;
        }
        .stage-card .title {
            color: var(--ink);
            font-size: 1.14rem;
            font-weight: 900;
            margin-top: .75rem;
        }
        .stage-card .body {
            color: var(--muted);
            font-size: .92rem;
            margin-top: .45rem;
            overflow-wrap: anywhere;
        }
        .callout {
            background: #fff7ed;
            border: 1px solid #fed7aa;
            border-left: 5px solid #f97316;
            border-radius: 8px;
            padding: .85rem 1rem;
            color: #7c2d12;
            margin: .5rem 0 1rem 0;
        }
        .insight {
            background: #ecfeff;
            border: 1px solid #bae6fd;
            border-left: 5px solid var(--medical-blue);
            border-radius: 8px;
            padding: .85rem 1rem;
            color: #164e63;
            margin: .4rem 0 1rem 0;
        }
        .capability-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
            margin: 12px 0 24px;
        }
        .capability-card {
            position: relative;
            overflow: hidden;
            min-height: 178px;
            background: linear-gradient(180deg, #ffffff 0%, #f7fbfc 100%);
            border: 1px solid rgba(21, 94, 117, .16);
            border-radius: 8px;
            padding: 1.1rem;
            box-shadow: 0 16px 34px rgba(16, 32, 51, .08);
        }
        .capability-card:before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 0;
            height: 5px;
            background: linear-gradient(90deg, #155e75, #0f9f8f);
        }
        .capability-icon {
            width: 42px;
            height: 42px;
            border-radius: 8px;
            display: grid;
            place-items: center;
            background: rgba(15, 159, 143, .12);
            border: 1px solid rgba(15, 159, 143, .22);
            color: #155e75;
            margin-bottom: .9rem;
        }
        .capability-icon svg {
            width: 24px;
            height: 24px;
            fill: none;
            stroke: currentColor;
            stroke-width: 1.9;
            stroke-linecap: round;
            stroke-linejoin: round;
        }
        .capability-title {
            color: #102033;
            font-size: 1.05rem;
            font-weight: 950;
            margin-bottom: .45rem;
        }
        .capability-body {
            color: #52677b;
            font-size: .92rem;
            line-height: 1.5;
        }
        .prediction-result {
            display: grid;
            grid-template-columns: 72px 1fr;
            gap: 1rem;
            align-items: center;
            background: linear-gradient(135deg, #0b3b4a 0%, #0f766e 100%);
            color: #ffffff;
            border-radius: 8px;
            padding: 1.25rem;
            margin: 1rem 0;
            border: 1px solid rgba(255,255,255,.18);
            box-shadow: 0 24px 54px rgba(16, 32, 51, .18);
        }
        .prediction-icon {
            width: 64px;
            height: 64px;
            border-radius: 8px;
            display: grid;
            place-items: center;
            background: rgba(255,255,255,.13);
            border: 1px solid rgba(255,255,255,.25);
        }
        .prediction-icon svg {
            width: 34px;
            height: 34px;
            fill: none;
            stroke: #ffffff;
            stroke-width: 1.8;
            stroke-linecap: round;
            stroke-linejoin: round;
        }
        .prediction-label {
            color: rgba(255,255,255,.72);
            font-size: .78rem;
            font-weight: 850;
            text-transform: uppercase;
        }
        .prediction-class {
            color: #ffffff;
            font-size: clamp(1.6rem, 3vw, 2.35rem);
            font-weight: 950;
            line-height: 1.05;
            margin: .25rem 0;
        }
        .prediction-meta {
            color: rgba(255,255,255,.82);
            font-size: .95rem;
            line-height: 1.45;
        }
        .selected-model-card {
            display: grid;
            grid-template-columns: minmax(0, 1.15fr) repeat(4, minmax(110px, .5fr));
            gap: 1rem;
            align-items: stretch;
            background: linear-gradient(135deg, #102033 0%, #155e75 100%);
            color: #ffffff;
            border-radius: 8px;
            padding: 1.15rem;
            margin: 1rem 0 1.2rem;
            box-shadow: 0 24px 54px rgba(16, 32, 51, .18);
        }
        .selected-model-main {
            border-right: 1px solid rgba(255,255,255,.18);
            padding-right: 1rem;
        }
        .selected-model-kicker,
        .selected-model-label {
            color: rgba(255,255,255,.72);
            font-size: .78rem;
            font-weight: 850;
            text-transform: uppercase;
        }
        .selected-model-name {
            color: #ffffff;
            font-size: clamp(1.45rem, 2.4vw, 2rem);
            font-weight: 950;
            line-height: 1.08;
            margin-top: .25rem;
        }
        .selected-model-value {
            color: #ffffff;
            font-size: 1.55rem;
            font-weight: 950;
            margin-top: .35rem;
        }
        .selected-model-chip {
            background: rgba(255,255,255,.11);
            border: 1px solid rgba(255,255,255,.18);
            border-radius: 8px;
            padding: .85rem;
        }
        .dataset-workbench {
            background: rgba(255,255,255,.86);
            border: 1px solid rgba(21, 94, 117, .16);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 18px 42px rgba(16, 32, 51, .09);
            margin: 1rem 0;
        }
        .small-note {
            color: var(--muted);
            font-size: .92rem;
        }
        .section-label {
            color: var(--medical-blue);
            font-weight: 700;
            text-transform: uppercase;
            font-size: .78rem;
            letter-spacing: .06em;
        }
        .overview-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .8rem;
            margin: 1rem 0;
        }
        .overview-card {
            background: #ffffff;
            border: 1px solid rgba(21, 94, 117, .14);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 14px 32px rgba(16, 32, 51, .08);
        }
        .overview-card .label {
            color: #52677b;
            font-size: .78rem;
            font-weight: 800;
            text-transform: uppercase;
        }
        .overview-card .value {
            margin-top: .25rem;
            color: #102033;
            font-size: 1.55rem;
            font-weight: 950;
        }
        .overview-card:nth-child(2) { border-top: 4px solid #0f9f8f; }
        .overview-card:nth-child(3) { border-top: 4px solid #f6a623; }
        .overview-card:nth-child(4) { border-top: 4px solid #e04f5f; }
        @media (max-width: 900px) {
            .fixed-flow-nav {
                position: relative;
                width: auto;
                left: auto;
                top: auto;
                bottom: auto;
                margin: 0 1rem 1rem;
                border: 1px solid #d8e3ec;
                border-radius: 8px;
            }
            .fixed-flow-menu {
                grid-template-columns: 1fr 1fr;
            }
            .main .block-container {
                padding-left: 1rem;
                max-width: 100%;
            }
            .landing-content {
                grid-template-columns: 1fr;
            }
            .overview-strip,
            .capability-grid {
                grid-template-columns: 1fr 1fr;
            }
        }
        @media (max-width: 560px) {
            .main .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .landing-hero {
                padding: 1.2rem;
            }
            .overview-strip,
            .capability-grid,
            .prediction-result,
            .selected-model-card {
                grid-template-columns: 1fr;
            }
            .selected-model-main {
                border-right: 0;
                border-bottom: 1px solid rgba(255,255,255,.18);
                padding-right: 0;
                padding-bottom: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="section-label">Ingenieria de Datos - Parkinson</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def landing_hero(file_name: str, df: pd.DataFrame, target: str) -> None:
    profile = dataset_profile(df, target)
    total_cells = max(profile["rows"] * profile["columns"], 1)
    completeness = max(0, min(100, 100 - (profile["missing"] / total_cells * 100)))
    class_counts = df[target].astype(str).value_counts(dropna=False)
    balance = 100
    if len(class_counts) > 1 and class_counts.max() > 0:
        balance = max(0, min(100, class_counts.min() / class_counts.max() * 100))
    numeric_share = max(0, min(100, profile["numeric"] / max(profile["columns"], 1) * 100))
    volume_score = max(8, min(100, profile["rows"] / 2))

    st.markdown(
        f"""
        <div class="landing-hero">
            <div class="landing-content">
                <div>
                    <div class="hero-icon-strip">
                        <div class="hero-icon-card">
                            <span class="hero-icon-symbol"><img src="https://cdn.jsdelivr.net/npm/lucide-static@0.468.0/icons/audio-lines.svg" alt=""></span>
                            <span class="hero-icon-text">Senales de voz</span>
                        </div>
                        <div class="hero-icon-card">
                            <span class="hero-icon-symbol"><img src="https://cdn.jsdelivr.net/npm/lucide-static@0.468.0/icons/brain.svg" alt=""></span>
                            <span class="hero-icon-text">Contexto Parkinson</span>
                        </div>
                        <div class="hero-icon-card">
                            <span class="hero-icon-symbol"><img src="https://cdn.jsdelivr.net/npm/lucide-static@0.468.0/icons/chart-no-axes-combined.svg" alt=""></span>
                            <span class="hero-icon-text">Modelos predictivos</span>
                        </div>
                    </div>
                    <h1 class="landing-title">Analisis de voz para apoyo en Parkinson</h1>
                    <p class="landing-copy">
                        Presentacion interactiva para explorar mediciones acusticas, validar la
                        calidad del dataset y comparar modelos de clasificacion antes de estimar
                        la clase de un nuevo registro.
                    </p>
                    <div class="hero-actions">
                        <span class="pill">{file_name}</span>
                        <span class="pill alt">Target: {target}</span>
                        <span class="pill alt">{profile["columns"]} variables</span>
                    </div>
                </div>
                <div class="hero-panel">
                    <div class="hero-panel-title">Pulso del dataset</div>
                    <div class="signal-row">
                        <div class="signal-label">Calidad</div>
                        <div class="signal-bar"><span style="width:{completeness:.0f}%"></span></div>
                    </div>
                    <div class="signal-row">
                        <div class="signal-label">Balance</div>
                        <div class="signal-bar"><span style="width:{balance:.0f}%"></span></div>
                    </div>
                    <div class="signal-row">
                        <div class="signal-label">Numerico</div>
                        <div class="signal-bar"><span style="width:{numeric_share:.0f}%"></span></div>
                    </div>
                    <div class="signal-row">
                        <div class="signal-label">Volumen</div>
                        <div class="signal-bar"><span style="width:{volume_score:.0f}%"></span></div>
                    </div>
                    <div class="hero-mini-grid">
                        <div class="mini-stat"><strong>{profile["rows"]}</strong><span>filas</span></div>
                        <div class="mini-stat"><strong>{profile["missing"]}</strong><span>faltantes</span></div>
                        <div class="mini-stat"><strong>{profile["duplicates"]}</strong><span>duplicados</span></div>
                        <div class="mini-stat"><strong>{len(class_counts)}</strong><span>clases</span></div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def overview_cards(df: pd.DataFrame, target: str) -> None:
    profile = dataset_profile(df, target)
    cards = [
        ("Registros", profile["rows"]),
        ("Variables", profile["columns"]),
        ("Variables numericas", profile["numeric"]),
        ("Clase objetivo", target),
    ]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, cards):
        col.markdown(
            f'<div class="overview-card"><div class="label">{label}</div><div class="value">{value}</div></div>',
            unsafe_allow_html=True,
        )


def render_dataset_workbench(file_name: str, df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, str]:
    files = list_dataset_files()
    st.markdown("<div class='dataset-workbench'>", unsafe_allow_html=True)
    st.subheader("Dataset activo")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        selected = st.selectbox(
            "Dataset disponible",
            files,
            index=files.index(file_name) if file_name in files else 0,
        )
        if selected != st.session_state.get("selected_dataset"):
            st.session_state.selected_dataset = selected
            st.session_state.target_column = infer_target_column(load_dataset(selected))
            st.session_state.quality_analyzed = False
            invalidate_pipeline()
            reset_flow_from("Inicio")
            request_scroll_top()
            st.rerun()
    with col_b:
        uploaded = st.file_uploader("Subir CSV o XLSX", type=["csv", "xlsx"])
        custom_name = st.text_input("Nombre opcional del archivo")
        if uploaded is not None and st.button("Guardar dataset", use_container_width=True):
            saved_name = save_uploaded_file(uploaded, custom_name)
            st.session_state.selected_dataset = saved_name
            st.session_state.target_column = infer_target_column(load_dataset(saved_name))
            st.session_state.quality_analyzed = False
            invalidate_pipeline()
            reset_flow_from("Inicio")
            st.success(f"Dataset guardado como {saved_name}")
            request_scroll_top()
            st.rerun()

    df = load_dataset(st.session_state.selected_dataset).copy()
    target = st.selectbox(
        "Variable objetivo",
        df.columns,
        index=list(df.columns).index(st.session_state.target_column),
        help="Columna que el modelo intentara clasificar.",
    )
    if target != st.session_state.target_column:
        st.session_state.target_column = target
        st.session_state.quality_analyzed = False
        invalidate_pipeline()
        reset_flow_from("Inicio")
        request_scroll_top()
        st.rerun()

    profile = dataset_profile(df, target)
    identifier_cols = detect_identifier_columns(df, target)
    class_values = df[target].astype(str).value_counts().index.tolist()
    labels = clinical_target_labels(target, class_values)

    metric_strip(
        [
            ("Registros", profile["rows"]),
            ("Columnas", profile["columns"]),
            ("Objetivo", "Estado clinico" if target.lower() == "status" else target),
            ("Clases", len(class_values)),
        ]
    )

    col_meta, col_dist = st.columns([1.05, .95])
    with col_meta:
        st.write(f"**Archivo activo:** {st.session_state.selected_dataset}")
        st.write(f"**Variable objetivo:** {target}")
        st.write(f"**Variables predictoras usadas:** {max(profile['columns'] - 1 - len(identifier_cols), 0)}")
        if identifier_cols:
            st.warning(
                "Columnas identificadoras detectadas y excluidas del modelo: "
                + ", ".join(identifier_cols)
                + ". Esto reduce riesgo de fuga de informacion."
            )
        st.dataframe(
            pd.DataFrame({"Valor": list(labels.keys()), "Etiqueta mostrada": list(labels.values())}),
            use_container_width=True,
            hide_index=True,
        )
    with col_dist:
        st.plotly_chart(target_plot(df, target), use_container_width=True)

    st.subheader("Vista rapida")
    selected_columns = st.multiselect(
        "Columnas a mostrar",
        df.columns.tolist(),
        default=df.columns[: min(8, len(df.columns))].tolist(),
    )
    row_limit = st.slider("Filas visibles", 5, min(len(df), 100), min(20, len(df)))
    visible_df = df[selected_columns].head(row_limit) if selected_columns else df.head(row_limit)
    st.dataframe(visible_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Descargar dataset activo",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(st.session_state.selected_dataset).stem}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
    return df, target


def callout(text: str) -> None:
    st.markdown(f"<div class='callout'>{text}</div>", unsafe_allow_html=True)


def insight(text: str) -> None:
    st.markdown(f"<div class='insight'>{text}</div>", unsafe_allow_html=True)


def list_dataset_files() -> list[str]:
    DATASET_DIR.mkdir(exist_ok=True)
    return sorted([p.name for p in DATASET_DIR.iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".xls"}])


@st.cache_data(show_spinner=False)
def load_dataset(file_name: str) -> pd.DataFrame:
    path = DATASET_DIR / file_name
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)


def save_uploaded_file(uploaded_file, file_name: str) -> str:
    DATASET_DIR.mkdir(exist_ok=True)
    suffix = Path(uploaded_file.name).suffix.lower()
    safe_name = file_name.strip() or Path(uploaded_file.name).stem
    safe_name = "".join(char if char.isalnum() or char in {"_", "-", " "} else "_" for char in safe_name).strip()
    path = DATASET_DIR / f"{safe_name}{suffix}"
    if suffix == ".csv":
        df = pd.read_csv(uploaded_file)
        df.to_csv(path, index=False)
    else:
        df = pd.read_excel(uploaded_file)
        df.to_excel(path, index=False)
    st.cache_data.clear()
    return path.name


def infer_target_column(df: pd.DataFrame) -> str:
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in ["status", "target", "class", "diagnosis", "species", "label"]:
        if candidate in lower_map:
            return lower_map[candidate]
    return df.columns[-1]


def detect_identifier_columns(df: pd.DataFrame, target: str | None = None) -> list[str]:
    identifiers = []
    for column in df.columns:
        if column == target:
            continue
        normalized = column.lower().strip()
        unique_ratio = df[column].nunique(dropna=True) / max(len(df), 1)
        if normalized in {"name", "id", "patient_id", "subject", "subject_id", "recording", "recording_id"}:
            identifiers.append(column)
        elif normalized.endswith("_id") and unique_ratio > 0.5:
            identifiers.append(column)
        elif df[column].dtype == "object" and unique_ratio > 0.85:
            identifiers.append(column)
    return identifiers


def clinical_target_labels(target: str, values: list[str]) -> dict[str, str]:
    if target.lower() == "status" and set(values).issubset({"0", "1"}):
        return {"0": "0 - control sano", "1": "1 - registro compatible con Parkinson"}
    return {value: value for value in values}


def next_page_for(page: str) -> str | None:
    if page not in FLOW_ORDER:
        return None
    idx = FLOW_ORDER.index(page)
    if idx + 1 >= len(FLOW_ORDER):
        return None
    return FLOW_ORDER[idx + 1]


def request_scroll_top() -> None:
    st.session_state["_scroll_top_requested"] = True


def confirm_and_continue(page: str, label: str, enabled: bool = True, help_text: str | None = None) -> None:
    next_page = next_page_for(page)
    disabled = not enabled
    if st.button(label, type="primary", use_container_width=True, disabled=disabled, help=help_text):
        complete_page(page)
        if next_page:
            st.session_state.navigation_page = next_page
            request_scroll_top()
        st.rerun()
    if disabled and help_text:
        st.info(help_text)


def get_active_dataset() -> tuple[str | None, pd.DataFrame | None]:
    file_name = st.session_state.get("selected_dataset")
    if not file_name:
        files = list_dataset_files()
        if not files:
            return None, None
        file_name = files[0]
        st.session_state.selected_dataset = file_name
    try:
        return file_name, load_dataset(file_name).copy()
    except Exception as exc:
        st.error(f"No se pudo cargar el dataset: {exc}")
        return file_name, None


def dataset_profile(df: pd.DataFrame, target: str | None = None) -> dict:
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numeric_cols]
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric": len(numeric_cols),
        "categorical": len(categorical_cols),
        "missing": missing_total,
        "duplicates": duplicate_rows,
        "target": target or "No seleccionada",
    }


def show_kpis(profile: dict) -> None:
    cols = st.columns(6)
    metrics = [
        ("Filas", profile["rows"]),
        ("Columnas", profile["columns"]),
        ("Numericas", profile["numeric"]),
        ("Categoricas", profile["categorical"]),
        ("Faltantes", profile["missing"]),
        ("Duplicados", profile["duplicates"]),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)


def render_pipeline() -> None:
    stages = [
        ("01", "Ingesta", "Archivo activo, variable objetivo y vista inmediata del dataset.", "DB"),
        ("02", "Control de calidad", "Faltantes, duplicados, tipos y columnas que pueden distorsionar el modelo.", "ECG"),
        ("03", "Dato procesado", "Imputacion, codificacion y escalamiento listos para scikit-learn.", "FX"),
        ("04", "Exploracion", "Distribuciones, correlaciones y diferencias entre clases.", "EDA"),
        ("05", "Modelos", "Seis clasificadores entrenables desde la interfaz.", "ML"),
        ("06", "Ranking", "F1, recall, ROC-AUC, matriz de confusion y tiempo de entrenamiento.", "F1"),
        ("07", "Decision", "Mejor modelo, variables relevantes, limites y prediccion de un nuevo registro.", "OK"),
    ]
    rows = [stages[:3], stages[3:5], stages[5:]]
    for row in rows:
        cols = st.columns(len(row))
        for col, (num, title, body, icon) in zip(cols, row):
            col.markdown(
                f"""
            <div class="stage-card">
                <div class="num">{num}</div>
                <div class="stage-icon">{icon}</div>
                <div class="title">{title}</div>
                <div class="body">{body}</div>
            </div>
                """,
                unsafe_allow_html=True,
            )


def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    total_rows = max(len(df), 1)
    summary = pd.DataFrame(
        {
            "Columna": df.columns,
            "Tipo": [str(dtype) for dtype in df.dtypes],
            "Valores faltantes": df.isna().sum().values,
            "% faltante": (df.isna().mean().values * 100).round(2),
            "Valores unicos": df.nunique(dropna=True).values,
        }
    )
    summary["Posible problema"] = np.select(
        [
            summary["% faltante"] > 40,
            summary["Valores unicos"] <= 1,
            summary["Valores unicos"] == total_rows,
        ],
        [
            "Muchos faltantes",
            "Sin variabilidad",
            "Identificador probable",
        ],
        default="Revisar segun contexto",
    )
    return summary


def class_balance_text(y: pd.Series) -> str:
    counts = y.value_counts(dropna=False)
    if counts.empty:
        return "No hay datos suficientes para evaluar la distribucion de clases."
    ratio = counts.min() / counts.max() if counts.max() else 0
    if len(counts) < 2:
        return "La variable objetivo tiene una sola clase; no es viable entrenar un clasificador."
    if ratio < 0.5:
        return "El dataset presenta desbalance de clases. Esto puede inflar accuracy y afectar recall de la clase minoritaria."
    return "La distribucion de clases es razonablemente balanceada para una comparacion inicial de modelos."


def missing_plot(df: pd.DataFrame):
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        return None
    plot_df = missing.reset_index()
    plot_df.columns = ["Columna", "Faltantes"]
    return px.bar(
        plot_df,
        x="Columna",
        y="Faltantes",
        color="Faltantes",
        color_continuous_scale=["#c7f9e9", MEDICAL_BLUE],
        title="Valores faltantes por columna",
    )


def target_plot(df: pd.DataFrame, target: str):
    counts = df[target].astype(str).value_counts(dropna=False).reset_index()
    counts.columns = ["Clase", "Registros"]
    return px.bar(
        counts,
        x="Clase",
        y="Registros",
        color="Clase",
        color_discrete_sequence=px.colors.qualitative.Set2,
        title="Distribucion de la variable objetivo",
    )


@st.cache_data(show_spinner=False)
def generate_profile_report_html(dataframe: pd.DataFrame) -> tuple[str | None, str | None]:
    try:
        from ydata_profiling import ProfileReport
    except ModuleNotFoundError:
        return None, "Para activar el reporte HTML completo instala ydata-profiling en Python 3.10 a 3.13."
    try:
        profile = ProfileReport(
            dataframe,
            title="Exploratory Data Analysis",
            explorative=True,
        )
        return profile.to_html(), None
    except Exception as exc:
        return None, f"No se pudo generar el reporte estadistico avanzado: {exc}"


def render_native_eda_report(df: pd.DataFrame, target: str, numeric_features: list[str]) -> None:
    st.subheader("Reporte estadistico avanzado")
    profile = dataset_profile(df, target)
    metric_strip(
        [
            ("Filas", profile["rows"]),
            ("Columnas", profile["columns"]),
            ("Faltantes", profile["missing"]),
            ("Duplicados", profile["duplicates"]),
        ]
    )

    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    col_a, col_b = st.columns(2)
    with col_a:
        if missing_counts.empty:
            st.success("No se detectaron valores faltantes.")
        else:
            missing_df = missing_counts.reset_index()
            missing_df.columns = ["Variable", "Faltantes"]
            st.plotly_chart(
                px.bar(missing_df, x="Variable", y="Faltantes", title="Valores faltantes por variable"),
                use_container_width=True,
            )
    with col_b:
        st.plotly_chart(target_plot(df, target), use_container_width=True)

    if numeric_features:
        st.subheader("Distribuciones numericas")
        selected_numeric = numeric_features[: min(8, len(numeric_features))]
        fig = make_subplots(rows=len(selected_numeric), cols=1, subplot_titles=selected_numeric)
        for row, column in enumerate(selected_numeric, start=1):
            fig.add_trace(go.Histogram(x=df[column], name=column, marker_color="#2A7F78"), row=row, col=1)
        fig.update_layout(height=max(320, 190 * len(selected_numeric)), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        col_box, col_scatter = st.columns(2)
        with col_box:
            box_var = st.selectbox("Variable para comparar por clase", numeric_features, key="advanced_box_var")
            st.plotly_chart(
                px.box(df, x=target, y=box_var, color=target, title=f"Dispersion de {box_var} por clase"),
                use_container_width=True,
            )
        with col_scatter:
            scatter_options = numeric_features[: min(12, len(numeric_features))]
            if len(scatter_options) >= 2:
                x_col = st.selectbox("Eje X", scatter_options, key="advanced_scatter_x")
                y_col = st.selectbox("Eje Y", scatter_options, index=1, key="advanced_scatter_y")
                st.plotly_chart(
                    px.scatter(df, x=x_col, y=y_col, color=target, title=f"Relacion {x_col} vs {y_col}"),
                    use_container_width=True,
                )

        corr_candidates = [col for col in numeric_features if df[col].nunique(dropna=True) > 1]
        if len(corr_candidates) >= 2:
            corr = df[corr_candidates[:24]].corr(numeric_only=True)
            st.plotly_chart(
                px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Matriz de correlacion"),
                use_container_width=True,
            )


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str], imputation: str, scaling: str):
    num_steps = [("imputer", SimpleImputer(strategy=imputation))]
    if scaling == "Estandarizacion Z-score":
        num_steps.append(("scaler", StandardScaler()))
    elif scaling == "Normalizacion Min-Max":
        num_steps.append(("scaler", MinMaxScaler()))

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def transformed_feature_names(preprocessor: ColumnTransformer, numeric_cols: list[str], categorical_cols: list[str]) -> list[str]:
    names: list[str] = []
    if numeric_cols:
        names.extend(numeric_cols)
    if categorical_cols:
        encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        names.extend(encoder.get_feature_names_out(categorical_cols).tolist())
    return names


def oversample_training_data(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    train_df = X_train.copy()
    train_df["__target__"] = y_train.values
    max_count = train_df["__target__"].value_counts().max()
    balanced = []
    for _, group in train_df.groupby("__target__"):
        balanced.append(group.sample(max_count, replace=True, random_state=RANDOM_STATE))
    balanced_df = pd.concat(balanced).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return balanced_df.drop(columns="__target__"), balanced_df["__target__"]


def preprocess_dataset(
    df: pd.DataFrame,
    target: str,
    missing_policy: str,
    imputation: str,
    drop_duplicates: bool,
    scaling: str,
    test_size: float,
    balance_training: bool,
) -> dict:
    before_profile = dataset_profile(df, target)
    working = df.copy()
    transformations = []

    if drop_duplicates:
        before = len(working)
        working = working.drop_duplicates()
        transformations.append(f"Duplicados eliminados: {before - len(working)}")

    working = working.dropna(subset=[target])

    if missing_policy == "Eliminar filas con faltantes":
        before = len(working)
        working = working.dropna()
        transformations.append(f"Filas con faltantes eliminadas: {before - len(working)}")
    else:
        transformations.append(f"Faltantes imputados: numericos con {imputation}; categoricos con moda")

    identifier_cols = detect_identifier_columns(working, target)
    X_raw = working.drop(columns=[target] + identifier_cols)
    y_raw = working[target]
    if identifier_cols:
        transformations.append(f"Identificadores excluidos del modelo: {', '.join(identifier_cols)}")

    numeric_cols = X_raw.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [col for col in X_raw.columns if col not in numeric_cols]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, imputation, scaling)
    X_processed_np = preprocessor.fit_transform(X_raw)
    feature_names = transformed_feature_names(preprocessor, numeric_cols, categorical_cols)
    X_processed = pd.DataFrame(X_processed_np, columns=feature_names, index=working.index)

    if scaling != "Sin escalamiento":
        transformations.append(scaling)
    if categorical_cols:
        transformations.append(f"Variables categoricas codificadas: {len(categorical_cols)}")

    label_encoder = LabelEncoder()
    y_encoded = pd.Series(label_encoder.fit_transform(y_raw.astype(str)), index=working.index, name=target)
    class_names = label_encoder.classes_.tolist()
    stratify = y_encoded if y_encoded.value_counts().min() >= 2 and y_encoded.nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed,
        y_encoded,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    if balance_training and y_train.nunique() > 1:
        X_train, y_train = oversample_training_data(X_train, y_train)
        transformations.append("Balanceo basico aplicado al conjunto de entrenamiento")

    after_df = pd.concat([X_processed, y_encoded], axis=1)
    after_profile = dataset_profile(after_df, target)

    return {
        "working_df": working,
        "X_raw": X_raw,
        "y_raw": y_raw,
        "X_processed": X_processed,
        "y_encoded": y_encoded,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "feature_names": feature_names,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "identifier_cols": identifier_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "before_profile": before_profile,
        "after_profile": after_profile,
        "transformations": transformations,
        "scaling": scaling,
        "target": target,
    }


def build_models(use_class_weight: bool) -> dict:
    tree_weight = "balanced" if use_class_weight else None
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=tree_weight, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight=tree_weight, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            class_weight=tree_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Support Vector Machine": SVC(class_weight=tree_weight, random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
    }


def build_extended_models(use_class_weight: bool) -> dict:
    tree_weight = "balanced" if use_class_weight else None
    models = build_models(use_class_weight)
    models.update(
        {
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=250,
                class_weight=tree_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE),
            "Ridge Classifier": RidgeClassifier(class_weight=tree_weight, random_state=RANDOM_STATE),
            "Linear Discriminant Analysis": LinearDiscriminantAnalysis(),
            "Quadratic Discriminant Analysis": QuadraticDiscriminantAnalysis(reg_param=0.1),
        }
    )
    return models


def model_descriptions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Logistic Regression", "Base", "Modelo lineal interpretable para clasificacion."],
            ["K-Nearest Neighbors", "Base", "Clasifica por similitud con registros cercanos."],
            ["Decision Tree", "Base", "Reglas de decision faciles de inspeccionar."],
            ["Random Forest", "Base", "Conjunto de arboles robusto para relaciones no lineales."],
            ["Support Vector Machine", "Base", "Separa clases maximizando margen entre grupos."],
            ["Naive Bayes", "Base", "Modelo probabilistico simple y rapido."],
            ["Extra Trees", "Adicional", "Bosque de arboles con divisiones mas aleatorias que Random Forest."],
            ["Gradient Boosting", "Adicional", "Modelo secuencial que corrige errores de arboles previos."],
            ["AdaBoost", "Adicional", "Ensamble que repondera observaciones dificiles."],
            ["Ridge Classifier", "Adicional", "Clasificador lineal regularizado, estable en datos correlacionados."],
            ["Linear Discriminant Analysis", "Adicional", "Modelo lineal basado en separacion estadistica entre clases."],
            ["Quadratic Discriminant Analysis", "Adicional", "Variante no lineal de discriminante estadistico."],
        ],
        columns=["Modelo", "Origen", "Descripcion"],
    )


def get_pycaret_catalog() -> tuple[pd.DataFrame | None, str | None]:
    try:
        from pycaret.classification import ClassificationExperiment

        exp = ClassificationExperiment()
        catalog = exp.models()
        if isinstance(catalog, pd.DataFrame) and not catalog.empty:
            return catalog.reset_index().rename(columns={"index": "ID"}), None
        return None, "PyCaret esta instalado, pero no devolvio catalogo de modelos sin ejecutar setup."
    except ModuleNotFoundError:
        return None, "PyCaret no esta instalado en este entorno."
    except Exception as exc:
        return None, f"No se pudo leer el catalogo PyCaret: {exc}"


def safe_roc_auc(model, X_test: pd.DataFrame, y_test: pd.Series, class_count: int) -> float | None:
    if class_count < 2:
        return None
    try:
        if hasattr(model, "predict_proba"):
            score_data = model.predict_proba(X_test)
        elif hasattr(model, "decision_function"):
            score_data = model.decision_function(X_test)
        else:
            return None
        if class_count == 2:
            if np.ndim(score_data) == 2:
                score_data = score_data[:, 1]
            return float(roc_auc_score(y_test, score_data))
        y_bin = label_binarize(y_test, classes=list(range(class_count)))
        return float(roc_auc_score(y_bin, score_data, average="weighted", multi_class="ovr"))
    except Exception:
        return None


def train_models(processed: dict, selected_models: list[str], use_class_weight: bool, primary_metric: str = "F1-score") -> dict:
    models = build_extended_models(use_class_weight)
    rows = []
    fitted_models = {}
    confusion_matrices = {}
    class_count = len(processed["class_names"])

    for name in selected_models:
        model = models[name]
        start = time.perf_counter()
        try:
            model.fit(processed["X_train"], processed["y_train"])
            elapsed = time.perf_counter() - start
            preds = model.predict(processed["X_test"])
            roc_auc = safe_roc_auc(model, processed["X_test"], processed["y_test"], class_count)
            rows.append(
                {
                    "Modelo": name,
                    "Accuracy": accuracy_score(processed["y_test"], preds),
                    "Precision": precision_score(processed["y_test"], preds, average="weighted", zero_division=0),
                    "Recall": recall_score(processed["y_test"], preds, average="weighted", zero_division=0),
                    "F1-score": f1_score(processed["y_test"], preds, average="weighted", zero_division=0),
                    "ROC-AUC": roc_auc,
                    "Tiempo entrenamiento (s)": elapsed,
                    "Estado": "Entrenado",
                }
            )
            fitted_models[name] = model
            confusion_matrices[name] = confusion_matrix(processed["y_test"], preds, labels=list(range(class_count)))
        except Exception as exc:
            rows.append(
                {
                    "Modelo": name,
                    "Accuracy": np.nan,
                    "Precision": np.nan,
                    "Recall": np.nan,
                    "F1-score": np.nan,
                    "ROC-AUC": np.nan,
                    "Tiempo entrenamiento (s)": time.perf_counter() - start,
                    "Estado": f"Error: {exc}",
                }
            )

    sort_metric = primary_metric if primary_metric in pd.DataFrame(rows).columns else "F1-score"
    results = pd.DataFrame(rows).sort_values([sort_metric, "F1-score"], ascending=False, na_position="last")
    trained_results = results[results["Estado"].eq("Entrenado")]
    return {
        "results": results,
        "models": fitted_models,
        "confusion": confusion_matrices,
        "best_model_name": trained_results.iloc[0]["Modelo"] if not trained_results.empty else None,
    }


def processed_comparison(processed: dict) -> pd.DataFrame:
    before = processed["before_profile"]
    after = processed["after_profile"]
    class_before = processed["y_raw"].astype(str).value_counts(normalize=True).mul(100).round(1).to_dict()
    class_after = processed["y_encoded"].value_counts(normalize=True).mul(100).round(1).to_dict()
    rows = [
        ("Valores faltantes", before["missing"], after["missing"], "Deben reducirse o quedar controlados antes del modelo."),
        ("Variables numericas", before["numeric"], after["numeric"], "Aumentan si se codifican categorias con one-hot."),
        ("Variables categoricas", before["categorical"], after["categorical"], "Deben convertirse para que scikit-learn pueda entrenar."),
        ("Registros duplicados", before["duplicates"], after["duplicates"], "Reducir duplicados ayuda a evitar sesgos repetidos."),
        ("Numero de variables", before["columns"], after["columns"], "Muestra el cambio de estructura tras transformar el dato."),
        ("Distribucion de clases", str(class_before), str(class_after), "Debe revisarse porque afecta precision, recall y F1."),
    ]
    return pd.DataFrame(rows, columns=["Indicador", "Antes", "Despues", "Interpretacion"])


def metrics_bar(results: pd.DataFrame):
    plot_df = results.melt(
        id_vars="Modelo",
        value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
        var_name="Metrica",
        value_name="Valor",
    )
    return px.bar(
        plot_df,
        x="Modelo",
        y="Valor",
        color="Metrica",
        barmode="group",
        color_discrete_sequence=[MEDICAL_BLUE, MEDICAL_GREEN, "#64748b", "#f59e0b"],
        title="Comparacion de metricas por modelo",
    )


def roc_bar(results: pd.DataFrame):
    roc_df = results.dropna(subset=["ROC-AUC"])
    if roc_df.empty:
        return None
    return px.bar(
        roc_df,
        x="Modelo",
        y="ROC-AUC",
        color="ROC-AUC",
        color_continuous_scale=["#c7f9e9", MEDICAL_BLUE],
        title="ROC-AUC por modelo",
    )


def time_bar(results: pd.DataFrame):
    return px.bar(
        results.sort_values("Tiempo entrenamiento (s)", ascending=True),
        x="Modelo",
        y="Tiempo entrenamiento (s)",
        color="Tiempo entrenamiento (s)",
        color_continuous_scale=["#d1fae5", "#0f766e"],
        title="Tiempo de entrenamiento por modelo",
    )


def confusion_heatmap(conf_matrix: np.ndarray, class_names: list[str], title: str):
    return px.imshow(
        conf_matrix,
        x=class_names,
        y=class_names,
        text_auto=True,
        color_continuous_scale="Blues",
        title=title,
        labels={"x": "Clase predicha", "y": "Clase real", "color": "Registros"},
    )


def feature_importance(best_model, feature_names: list[str]) -> pd.DataFrame | None:
    if hasattr(best_model, "feature_importances_"):
        values = best_model.feature_importances_
        method = "Nativa del modelo"
    elif hasattr(best_model, "coef_") and np.ndim(best_model.coef_) <= 2:
        values = np.mean(np.abs(best_model.coef_), axis=0)
        method = "Coeficientes del modelo"
    else:
        return None
    return (
        pd.DataFrame({"Variable": feature_names, "Importancia": values, "Metodo": method})
        .sort_values("Importancia", ascending=False)
        .head(15)
    )


@st.cache_data(show_spinner=False)
def permutation_feature_importance(
    model_name: str,
    _model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    scoring: str,
) -> pd.DataFrame:
    result = permutation_importance(
        _model,
        X_test,
        y_test,
        n_repeats=12,
        random_state=RANDOM_STATE,
        scoring=scoring,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "Variable": feature_names,
                "Importancia": result.importances_mean,
                "Desviacion": result.importances_std,
                "Metodo": f"Permutation importance ({model_name})",
            }
        )
        .sort_values("Importancia", ascending=False)
        .head(15)
    )


def scoring_for_metric(metric: str) -> str:
    return {
        "Accuracy": "accuracy",
        "Precision": "precision_weighted",
        "Recall": "recall_weighted",
        "F1-score": "f1_weighted",
        "ROC-AUC": "roc_auc_ovr_weighted",
    }.get(metric, "f1_weighted")


def prediction_icon_svg() -> str:
    return """
        <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 4.5A3.5 3.5 0 0 0 8.5 8v.4A3.8 3.8 0 0 0 6 12a3.8 3.8 0 0 0 2.5 3.6v.4A3.5 3.5 0 0 0 12 19.5"></path>
            <path d="M12 4.5A3.5 3.5 0 0 1 15.5 8v.4A3.8 3.8 0 0 1 18 12a3.8 3.8 0 0 1-2.5 3.6v.4A3.5 3.5 0 0 1 12 19.5"></path>
            <path d="M12 4.5v15"></path>
            <path d="M4 12h3"></path>
            <path d="M17 12h3"></path>
        </svg>
    """


def display_class_label(processed: dict, raw_label: object) -> str:
    target = processed.get("target", "target")
    labels = clinical_target_labels(target, [str(raw_label)])
    return labels.get(str(raw_label), str(raw_label))


def render_prediction_result(result: dict) -> None:
    label = result["display_labels"][0] if result["display_labels"] else "Sin resultado"
    probability = result.get("top_probability")
    probability_text = f" Score estimado: {probability:.1%}." if probability is not None else ""
    count_text = "Nuevo paciente" if result["count"] == 1 else f"{result['count']} registros"
    st.markdown(
        f"""
        <div class="prediction-result">
            <div class="prediction-icon">{prediction_icon_svg()}</div>
            <div>
                <div class="prediction-label">Resultado estimado para {escape(count_text)}</div>
                <div class="prediction-class">{escape(label)}</div>
                <div class="prediction-meta">Modelo: {escape(result["model"])}.{escape(probability_text)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_selected_model_card(results: pd.DataFrame, best_name: str, primary_metric: str) -> None:
    if results.empty or not best_name:
        return
    best_row = results[results["Modelo"].eq(best_name)]
    row = best_row.iloc[0] if not best_row.empty else results.iloc[0]
    accuracy_value = row.get("Accuracy", np.nan)
    precision_value = row.get("Precision", np.nan)
    f1_value = row.get("F1-score", np.nan)
    roc_value = row.get("ROC-AUC", np.nan)
    train_time = row.get("Tiempo entrenamiento (s)", np.nan)

    def fmt(value: object) -> str:
        return "No aplica" if pd.isna(value) else f"{float(value):.3f}"

    st.markdown(
        f"""
        <div class="selected-model-card">
            <div class="selected-model-main">
                <div class="selected-model-kicker">Modelo seleccionado</div>
                <div class="selected-model-name">{escape(str(best_name))}</div>
            </div>
            <div class="selected-model-chip">
                <div class="selected-model-label">Accuracy</div>
                <div class="selected-model-value">{fmt(accuracy_value)}</div>
            </div>
            <div class="selected-model-chip">
                <div class="selected-model-label">Precision</div>
                <div class="selected-model-value">{fmt(precision_value)}</div>
            </div>
            <div class="selected-model-chip">
                <div class="selected-model-label">F1-score</div>
                <div class="selected-model-value">{fmt(f1_value)}</div>
            </div>
            <div class="selected-model-chip">
                <div class="selected-model-label">ROC-AUC</div>
                <div class="selected-model-value">{fmt(roc_value)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not pd.isna(train_time):
        st.caption(f"Tiempo de entrenamiento del modelo seleccionado: {float(train_time):.3f} segundos.")


def prediction_controls(processed: dict, model_pack: dict) -> None:
    if not model_pack or not model_pack.get("best_model_name"):
        st.info("Entrena modelos primero para habilitar predicciones.")
        return

    best_name = model_pack["best_model_name"]
    model = model_pack["models"][best_name]
    mode = st.radio("Modo de prediccion", ["Seleccionar fila del dataset", "Formulario manual", "Cargar CSV"], horizontal=True)

    if mode == "Seleccionar fila del dataset":
        row_index = st.number_input(
            "Indice de fila",
            min_value=0,
            max_value=max(len(processed["X_raw"]) - 1, 0),
            value=0,
            step=1,
        )
        raw_input = processed["X_raw"].iloc[[int(row_index)]]
        st.dataframe(raw_input, use_container_width=True)
    elif mode == "Cargar CSV":
        uploaded = st.file_uploader("CSV con las mismas columnas predictoras", type=["csv"])
        if uploaded is None:
            st.info("Carga un CSV para predecir uno o varios registros.")
            return
        raw_input = pd.read_csv(uploaded)
        missing_cols = [col for col in processed["X_raw"].columns if col not in raw_input.columns]
        extra_cols = [col for col in raw_input.columns if col not in processed["X_raw"].columns]
        if missing_cols:
            st.error("Faltan columnas requeridas: " + ", ".join(missing_cols))
            return
        if extra_cols:
            st.warning("Columnas extra ignoradas: " + ", ".join(extra_cols))
        raw_input = raw_input[processed["X_raw"].columns]
        st.dataframe(raw_input.head(20), use_container_width=True)
    else:
        values = {}
        groups = grouped_existing_columns(processed["X_raw"].columns.tolist())
        for group, columns in groups.items():
            with st.expander(group, expanded=group in list(groups.keys())[:2]):
                cols = st.columns(2)
                for idx, column in enumerate(columns):
                    with cols[idx % 2]:
                        if column in processed["numeric_cols"]:
                            series = pd.to_numeric(processed["X_raw"][column], errors="coerce")
                            default = float(series.median()) if series.notna().any() else 0.0
                            min_seen = float(series.min()) if series.notna().any() else None
                            max_seen = float(series.max()) if series.notna().any() else None
                            values[column] = st.number_input(
                                column,
                                value=default,
                                help=describe_variable(column) + (f" Rango observado: {min_seen:.3f} a {max_seen:.3f}." if min_seen is not None else ""),
                            )
                        else:
                            options = sorted(processed["X_raw"][column].dropna().astype(str).unique().tolist())
                            values[column] = st.selectbox(column, options or [""], help=describe_variable(column))
        raw_input = pd.DataFrame([values])

    if st.button("Estimar clase", type="primary", use_container_width=True):
        processed_input = processed["preprocessor"].transform(raw_input)
        processed_input = pd.DataFrame(processed_input, columns=processed["feature_names"])
        pred_codes = model.predict(processed_input)
        pred_labels = processed["label_encoder"].inverse_transform(pred_codes)
        display_labels = [display_class_label(processed, label) for label in pred_labels]
        top_probability = None
        if hasattr(model, "predict_proba") and len(pred_labels) == 1:
            probabilities = model.predict_proba(processed_input)[0]
            top_probability = float(np.max(probabilities))
        st.session_state.prediction_result = {
            "model": best_name,
            "labels": pred_labels.tolist(),
            "display_labels": display_labels,
            "count": len(pred_labels),
            "top_probability": top_probability,
            "raw_input": raw_input.copy(),
        }

    result = st.session_state.get("prediction_result")
    if result:
        render_prediction_result(result)
        if result["count"] > 1:
            st.dataframe(
                pd.DataFrame(
                    {
                        "Registro": range(1, result["count"] + 1),
                        "Clase estimada": result["display_labels"],
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        if hasattr(model, "predict_proba") and result["count"] == 1:
            processed_input = processed["preprocessor"].transform(result["raw_input"])
            processed_input = pd.DataFrame(processed_input, columns=processed["feature_names"])
            probabilities = model.predict_proba(processed_input)[0]
            prob_df = pd.DataFrame(
                {
                    "Clase": [display_class_label(processed, label) for label in processed["class_names"]],
                    "Score/probabilidad": probabilities,
                }
            )
            st.dataframe(prob_df.sort_values("Score/probabilidad", ascending=False), use_container_width=True, hide_index=True)
        clinical_notice("Este resultado es orientativo y no sustituye una evaluacion clinica.")


def sidebar() -> str:
    with st.sidebar:
        logo_path = Path("img") / "niats.png"
        if logo_path.exists():
            st.image(str(logo_path), width=120)
        st.markdown("## Parkinson Data Lab")
        st.caption("EDA and AutoML")
        nav_items = {
            "Inicio": "Inicio",
            "Calidad de datos": "Calidad de datos",
            "Analisis exploratorio": "Analisis exploratorio",
            "Preparacion": "Preparacion",
            "Entrenamiento": "Entrenamiento",
            "Evaluacion": "Evaluacion",
            "Prediccion": "Prediccion",
        }
        available = accessible_pages()
        current_page = st.session_state.get("navigation_page", available[-1] if available else "Inicio")
        if current_page not in available:
            current_page = available[-1]
            st.session_state.navigation_page = current_page
        st.markdown("Menu principal")
        selected = current_page
        for label, page in nav_items.items():
            if page not in available:
                continue
            button_type = "primary" if page == current_page else "secondary"
            if st.button(label, key=f"nav_{page}", use_container_width=True, type=button_type):
                st.session_state.navigation_page = page
                selected = page
                request_scroll_top()
                st.rerun()
        st.markdown("---")
        if not st.session_state.get("flow_completed"):
            st.caption("Confirma cada paso para abrir el siguiente.")
        else:
            st.caption("Flujo completo: todas las secciones estan disponibles.")
    return selected


def scroll_to_top_on_section_change(selected_section: str) -> None:
    previous_section = st.session_state.get("_last_rendered_section")
    st.session_state["_last_rendered_section"] = selected_section
    should_scroll = st.session_state.pop("_scroll_top_requested", False) or previous_section != selected_section
    if not should_scroll:
        return
    components.html(
        """
        <script>
        const root = window.parent;
        function scrollTopNow() {
            try { root.scrollTo({ top: 0, left: 0, behavior: "auto" }); } catch (error) {}
            const doc = root.document;
            const targets = [
                doc.scrollingElement,
                doc.documentElement,
                doc.body,
                doc.querySelector('[data-testid="stAppViewContainer"]'),
                doc.querySelector('[data-testid="stMain"]'),
                doc.querySelector('.main'),
                doc.querySelector('section.main'),
                doc.querySelector('main')
            ].filter(Boolean);
            targets.forEach((node) => {
                try { node.scrollTop = 0; node.scrollLeft = 0; } catch (error) {}
            });
            const topBlock = doc.querySelector('[data-testid="stAppViewContainer"]');
            if (topBlock) {
                try { topBlock.scrollIntoView({ block: "start", inline: "nearest", behavior: "auto" }); } catch (error) {}
            }
        }
        [0, 50, 150, 300, 600, 1000, 1600, 2200].forEach((delay) => setTimeout(scrollTopNow, delay));
        </script>
        """,
        height=0,
        width=0,
    )


def ensure_preprocessed(df: pd.DataFrame, target: str) -> dict:
    controls = st.session_state.get(
        "preprocess_controls",
        {
            "missing_policy": "Imputar valores faltantes",
            "imputation": "median",
            "drop_duplicates": True,
            "scaling": "Estandarizacion Z-score",
            "test_size": 0.2,
            "balance_training": False,
        },
    )
    key = (
        st.session_state.get("selected_dataset"),
        target,
        controls["missing_policy"],
        controls["imputation"],
        controls["drop_duplicates"],
        controls["scaling"],
        controls["test_size"],
        controls["balance_training"],
    )
    if st.session_state.get("processed_key") != key:
        st.session_state.processed_data = preprocess_dataset(
            df,
            target,
            controls["missing_policy"],
            controls["imputation"],
            controls["drop_duplicates"],
            controls["scaling"],
            controls["test_size"],
            controls["balance_training"],
        )
        st.session_state.processed_key = key
        st.session_state.model_pack = None
    return st.session_state.processed_data


def main() -> None:
    init_state()
    apply_theme()
    inject_css()
    selected_section = sidebar()
    scroll_to_top_on_section_change(selected_section)
    file_name, df = get_active_dataset()

    if df is None:
        hero("Parkinson Data Lab", "Carga un archivo CSV o XLSX para iniciar el pipeline.")
        st.info("No hay datasets disponibles en la carpeta datasets.")
        return

    default_target = infer_target_column(df)
    st.session_state.setdefault("target_column", default_target)
    if st.session_state.target_column not in df.columns:
        st.session_state.target_column = default_target
    target = st.session_state.target_column

    if selected_section == "Inicio":
        landing_hero(file_name, df, target)
        df, target = render_dataset_workbench(file_name, df, target)
        confirm_and_continue(
            "Inicio",
            "Confirmar dataset y continuar a calidad",
            enabled=target in df.columns and df[target].nunique(dropna=True) >= 2,
            help_text="Selecciona una variable objetivo con al menos dos clases para continuar.",
        )

    elif selected_section == "Calidad de datos":
        page_header(
            "Calidad de datos",
            "Antes de entrenar, revisa si hay faltantes, duplicados, identificadores, valores constantes, outliers o desbalance que puedan afectar el resultado.",
            "Validar",
        )
        if st.button("Analizar calidad", type="primary", use_container_width=True):
            st.session_state.quality_analyzed = True
        show_kpis(dataset_profile(df, target))
        quality = quality_table(df)
        identifier_cols = detect_identifier_columns(df, target)
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        constant_cols = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]
        infinite_count = int(np.isinf(df[numeric_cols]).sum().sum()) if numeric_cols else 0
        outlier_cols = []
        for col in numeric_cols:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                count = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
                if count:
                    outlier_cols.append(f"{col} ({count})")
        rows = [
            {
                "Estado": "Correcto" if df.isna().sum().sum() == 0 else "Revisar",
                "Hallazgo": f"{int(df.isna().sum().sum())} valores faltantes",
                "Por que importa": "Los modelos no entrenan bien con celdas vacias sin una estrategia clara.",
                "Accion": "Imputar o eliminar filas segun la configuracion de Preparacion.",
            },
            {
                "Estado": "Correcto" if df.duplicated().sum() == 0 else "Revisar",
                "Hallazgo": f"{int(df.duplicated().sum())} filas duplicadas",
                "Por que importa": "Duplicados pueden repetir evidencia y sesgar el aprendizaje.",
                "Accion": "Eliminar duplicados si la opcion esta activa.",
            },
            {
                "Estado": "Revisar" if identifier_cols else "Correcto",
                "Hallazgo": "Identificadores: " + (", ".join(identifier_cols) if identifier_cols else "no detectados"),
                "Por que importa": "Un identificador puede causar fuga de informacion si entra como predictor.",
                "Accion": "Excluir identificadores del modelo por defecto.",
            },
            {
                "Estado": "Revisar" if constant_cols else "Correcto",
                "Hallazgo": "Columnas constantes: " + (", ".join(constant_cols) if constant_cols else "no detectadas"),
                "Por que importa": "No aportan informacion para clasificar.",
                "Accion": "Revisar y excluir si aparecen en datos reales.",
            },
            {
                "Estado": "Revisar" if infinite_count else "Correcto",
                "Hallazgo": f"{infinite_count} valores infinitos",
                "Por que importa": "Pueden romper escalamiento y metricas.",
                "Accion": "Corregir o reemplazar antes de entrenar.",
            },
            {
                "Estado": "Revisar" if outlier_cols else "Correcto",
                "Hallazgo": "Outliers: " + (", ".join(outlier_cols[:5]) if outlier_cols else "no detectados por IQR"),
                "Por que importa": "Pueden influir en modelos sensibles a escala.",
                "Accion": "Visualizar con boxplots y aplicar escalamiento robusto si corresponde.",
            },
            {
                "Estado": "Revisar" if "desbalance" in class_balance_text(df[target]).lower() else "Correcto",
                "Hallazgo": class_balance_text(df[target]),
                "Por que importa": "El desbalance puede ocultar fallos de sensibilidad.",
                "Accion": "Usar pesos de clase o priorizar F1/Sensibilidad al evaluar.",
            },
        ]
        st.subheader("Hallazgos accionables")
        st.dataframe(findings_table(rows), use_container_width=True, hide_index=True)
        st.subheader("Detalle por columna")
        st.dataframe(quality, use_container_width=True, hide_index=True)
        missing_fig = missing_plot(df)
        col_a, col_b = st.columns(2)
        with col_a:
            if missing_fig is None:
                st.success("No se detectaron valores faltantes.")
            else:
                st.plotly_chart(missing_fig, use_container_width=True)
                insight("Este grafico identifica columnas que requieren imputacion, eliminacion o revision antes del modelo.")
        with col_b:
            st.plotly_chart(target_plot(df, target), use_container_width=True)
            insight(class_balance_text(df[target]))
        problematic = quality[quality["Posible problema"].isin(["Muchos faltantes", "Sin variabilidad", "Identificador probable"])]
        if problematic.empty:
            st.info("No se detectaron columnas criticamente problematicas con las reglas automaticas.")
        else:
            st.warning("Columnas a revisar antes del modelado:")
            st.dataframe(problematic, use_container_width=True)
        confirm_and_continue(
            "Calidad de datos",
            "Confirmar revision de calidad y continuar",
            enabled=st.session_state.get("quality_analyzed", False),
            help_text="Ejecuta 'Analizar calidad' antes de avanzar.",
        )

    elif selected_section == "Analisis exploratorio":
        page_header(
            "Analisis exploratorio",
            "Explora distribuciones, valores extremos y relaciones entre variables sin perder el contexto acustico de cada medicion.",
            "Explorar",
        )
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if target in numeric_cols:
            numeric_features = [col for col in numeric_cols if col != target]
        else:
            numeric_features = numeric_cols
        view_mode = st.segmented_control("Nivel de detalle", ["Vista rapida", "Vista tecnica"], default="Vista rapida")
        with st.expander("Reporte estadistico avanzado"):
            st.write("Genera un reporte exploratorio completo con resumen de variables, distribuciones, faltantes, correlaciones e interacciones.")
            if st.button("Generar reporte estadistico", use_container_width=True):
                with st.spinner("Generando reporte estadistico..."):
                    profile_html, profile_error = generate_profile_report_html(df)
                if profile_error:
                    st.info(profile_error)
                    st.session_state.profile_html = None
                    st.session_state.native_profile_ready = True
                else:
                    st.session_state.profile_html = profile_html
                    st.session_state.native_profile_ready = False
            if st.session_state.get("profile_html"):
                components.html(st.session_state.profile_html, height=900, scrolling=True)
            elif st.session_state.get("native_profile_ready"):
                render_native_eda_report(df, target, numeric_features)

        st.subheader("Estadisticas descriptivas")
        if view_mode == "Vista rapida":
            desc = df[numeric_features].describe().T if numeric_features else pd.DataFrame()
            if not desc.empty:
                quick = pd.DataFrame(
                    {
                        "Promedio": desc["mean"],
                        "Mediana": df[numeric_features].median(numeric_only=True),
                        "Desviacion estandar": desc["std"],
                        "Minimo": desc["min"],
                        "Maximo": desc["max"],
                        "Rango intercuartilico": desc["75%"] - desc["25%"],
                    }
                ).round(3)
                st.dataframe(quick, use_container_width=True)
        else:
            st.dataframe(df.describe(include="all").T, use_container_width=True)

        with st.expander("Glosario de variables acusticas"):
            glossary_rows = []
            for group, cols in grouped_existing_columns(numeric_features).items():
                for column in cols:
                    glossary_rows.append({"Grupo": group, "Variable": column, "Descripcion": describe_variable(column)})
            st.dataframe(pd.DataFrame(glossary_rows), use_container_width=True, hide_index=True)

        if numeric_features:
            grouped = grouped_existing_columns(numeric_features)
            selected_group = st.selectbox("Grupo de variables", list(grouped.keys()))
            selected_numeric = st.multiselect(
                "Variables numericas para explorar (maximo 4)",
                grouped[selected_group],
                default=grouped[selected_group][: min(4, len(grouped[selected_group]))],
            )
            selected_numeric = selected_numeric[:4]
            if selected_numeric:
                fig = make_subplots(rows=len(selected_numeric), cols=1, subplot_titles=selected_numeric)
                for i, col in enumerate(selected_numeric, 1):
                    unit = unit_for(col)
                    fig.add_trace(go.Histogram(x=df[col], name=col, marker_color="#2A7F78"), row=i, col=1)
                    fig.update_xaxes(title_text=f"{col} ({unit})" if unit else col, row=i, col=1)
                fig.update_layout(height=max(300, 230 * len(selected_numeric)), showlegend=False, title="Distribucion de variables numericas")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Observa concentraciones, asimetrias y rangos antes de decidir escalamiento o revisar outliers.")

                box_var = st.selectbox("Variable para boxplot", selected_numeric)
                st.plotly_chart(px.box(df, x=target, y=box_var, color=target, title=f"Valores extremos de {box_var} por clase"), use_container_width=True)
                st.caption("El boxplot compara dispersion y posibles valores extremos entre clases de la variable objetivo.")

            corr_candidates = [col for col in numeric_cols if df[col].nunique(dropna=True) > 1]
            if len(corr_candidates) >= 2:
                corr = df[corr_candidates[:24]].corr(numeric_only=True)
                st.plotly_chart(
                    px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Heatmap de correlacion"),
                    use_container_width=True,
                )
                st.caption("La correlacion ayuda a detectar variables redundantes o relaciones fuertes que pueden influir en el modelo.")
        else:
            st.info("No hay variables numericas suficientes para graficos exploratorios.")
        confirm_and_continue("Analisis exploratorio", "Confirmar analisis exploratorio y continuar")

    elif selected_section == "Preparacion":
        page_header(
            "Preparacion de datos",
            "Configura como se limpiara y transformara el dataset antes de entrenar. Cada paso muestra su efecto sobre el dato.",
            "Preparar",
        )
        with st.form("preprocess_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                target = st.selectbox("Variable objetivo", df.columns, index=list(df.columns).index(target))
                missing_policy = st.selectbox("Valores faltantes", ["Imputar valores faltantes", "Eliminar filas con faltantes"])
                imputation = st.selectbox("Imputacion numerica", ["median", "mean"], index=0)
            with col2:
                drop_dup = st.checkbox("Eliminar duplicados", value=True)
                scaling = st.selectbox("Escalamiento", ["Estandarizacion Z-score", "Normalizacion Min-Max", "Sin escalamiento"])
            with col3:
                test_size = st.slider("Proporcion test", 0.1, 0.5, 0.2, 0.05)
                balance_training = st.checkbox("Balanceo basico del train", value=False)
            submitted = st.form_submit_button("Aplicar preparacion", use_container_width=True)
        if submitted:
            st.session_state.target_column = target
            st.session_state.preprocess_controls = {
                "missing_policy": missing_policy,
                "imputation": imputation,
                "drop_duplicates": drop_dup,
                "scaling": scaling,
                "test_size": test_size,
                "balance_training": balance_training,
            }
            st.session_state.processed_key = None
            st.session_state.model_pack = None
            reset_flow_from("Preparacion")
        processed = ensure_preprocessed(df, st.session_state.target_column)
        st.subheader("Pipeline aplicado")
        missing_before = processed["before_profile"]["missing"]
        missing_text = (
            f"{missing_before} valores tratados con {processed['transformations'][0] if processed['transformations'] else 'configuracion actual'}"
            if missing_before
            else "No se requiere: el dataset no contiene valores faltantes"
        )
        prep_steps = pd.DataFrame(
            [
                ["1. Identificadores", "Corregido" if processed["identifier_cols"] else "Correcto", ", ".join(processed["identifier_cols"]) if processed["identifier_cols"] else "No se detectaron identificadores usados como predictores"],
                ["2. Faltantes", "Correcto", missing_text],
                ["3. Escalado", "Corregido" if processed["scaling"] != "Sin escalamiento" else "Correcto", f"{processed['scaling']} | {len(processed['numeric_cols'])} variables numericas"],
                ["4. Codificacion", "Corregido" if processed["categorical_cols"] else "Correcto", f"{len(processed['categorical_cols'])} variables categoricas codificadas"],
                ["5. Particion", "Correcto", f"{len(processed['X_train'])} registros train | {len(processed['X_test'])} registros test"],
                ["6. Balanceo", "Corregido" if st.session_state.preprocess_controls.get("balance_training") else "Correcto", "Balanceo aplicado solo al conjunto de entrenamiento" if st.session_state.preprocess_controls.get("balance_training") else "Pesos de clase disponibles en entrenamiento"],
            ],
            columns=["Paso", "Estado", "Efecto cuantitativo"],
        )
        st.dataframe(prep_steps, use_container_width=True, hide_index=True)
        st.dataframe(processed_comparison(processed), use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("Dataset antes del preprocesamiento")
            st.dataframe(processed["working_df"].head(10), use_container_width=True)
        with col_b:
            st.write("Dataset despues del preprocesamiento")
            st.dataframe(pd.concat([processed["X_processed"], processed["y_encoded"]], axis=1).head(10), use_container_width=True)
        with st.expander("Que significan estos pasos"):
            st.write("**Imputacion:** reemplaza valores faltantes con una regla definida, como mediana o promedio.")
            st.write("**Escalado:** coloca variables numericas en escalas comparables para modelos sensibles a magnitud.")
            st.write("**Balanceo:** reduce sesgo hacia la clase mayoritaria. Si se aplica remuestreo, solo se hace en train.")
            st.write("**Particion:** separa datos para entrenar y validar sin evaluar sobre lo mismo que se aprende.")
        confirm_and_continue(
            "Preparacion",
            "Confirmar preparacion y continuar",
            enabled=processed is not None and processed["X_train"].shape[1] > 0,
            help_text="La preparacion debe generar al menos una variable predictora.",
        )

    elif selected_section == "Entrenamiento":
        page_header(
            "Entrenamiento",
            "Selecciona modelos, metrica principal y estrategia de balanceo. El ranking se calcula con resultados reales de la sesion.",
            "Modelar",
        )
        processed = ensure_preprocessed(df, target)
        base_models = list(build_models(False).keys())
        all_models = list(build_extended_models(False).keys())
        descriptions = model_descriptions()
        st.dataframe(descriptions, use_container_width=True, hide_index=True)
        with st.expander("Catalogo PyCaret disponible en el entorno"):
            pycaret_catalog, pycaret_message = get_pycaret_catalog()
            if pycaret_catalog is not None:
                st.dataframe(pycaret_catalog, use_container_width=True, hide_index=True)
                st.caption("Estos modelos dependen de PyCaret y de un setup activo. El entrenamiento principal de esta app usa equivalentes scikit-learn para mantener compatibilidad local.")
            else:
                st.info(pycaret_message)
                st.caption("Puedes instalar PyCaret en un entorno compatible si deseas usar su flujo AutoML completo. En este entorno actual se ofrecen modelos adicionales entrenables con scikit-learn.")
        available_models = all_models
        extra_models = [model for model in all_models if model not in base_models]
        selected_models = st.multiselect(
            "Modelos a comparar",
            available_models,
            default=base_models,
            help=(
                "Los modelos base ya estan seleccionados. Puedes agregar otros modelos "
                "desde este mismo selector: Extra Trees, Gradient Boosting, AdaBoost, "
                "Ridge Classifier, Linear Discriminant Analysis y Quadratic Discriminant Analysis."
            ),
        )
        st.caption("Modelos adicionales disponibles: " + ", ".join(extra_models))
        primary_metric = st.selectbox("Metrica principal", ["F1-score", "Recall", "ROC-AUC", "Accuracy", "Precision"], index=0)
        st.session_state.primary_metric = primary_metric
        col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
        with col_cfg1:
            st.number_input("Numero de folds", min_value=2, max_value=10, value=5, help="Reservado para validacion cruzada futura en este flujo scikit-learn.")
        with col_cfg2:
            st.number_input("Semilla", min_value=1, value=RANDOM_STATE)
        with col_cfg3:
            use_class_weight = st.checkbox("Pesos de clase", value=True)
        col1, col2, col3 = st.columns(3)
        col1.metric("Registros train", len(processed["X_train"]))
        col2.metric("Registros test", len(processed["X_test"]))
        col3.metric("Variables procesadas", processed["X_train"].shape[1])
        if st.button("Entrenar y comparar modelos", type="primary", use_container_width=True):
            if processed["y_encoded"].nunique() < 2:
                st.error("La variable objetivo necesita al menos dos clases para entrenar modelos de clasificacion.")
            elif not selected_models:
                st.error("Selecciona al menos un modelo.")
            else:
                progress = st.progress(0)
                status = st.empty()
                for idx, model_name in enumerate(selected_models, start=1):
                    status.write(f"Procesando: {model_name}")
                    progress.progress(idx / max(len(selected_models), 1))
                    time.sleep(0.05)
                st.session_state.model_pack = train_models(processed, selected_models, use_class_weight, primary_metric)
                st.session_state.prediction_result = None
                st.success("Entrenamiento completado.")
        if st.session_state.get("model_pack"):
            results = st.session_state.model_pack["results"].sort_values(primary_metric, ascending=False, na_position="last")
            st.dataframe(results.style.format(precision=4), use_container_width=True)
            st.caption("Accuracy = exactitud global. Precision = precision positiva. Recall = sensibilidad/exhaustividad. F1 = equilibrio entre precision y sensibilidad.")
        confirm_and_continue(
            "Entrenamiento",
            "Confirmar entrenamiento y continuar",
            enabled=st.session_state.get("model_pack") is not None,
            help_text="Entrena y compara al menos un modelo antes de avanzar.",
        )

    elif selected_section == "Evaluacion":
        page_header(
            "Evaluacion",
            "Compara modelos, revisa el ganador segun la metrica elegida y observa donde aparecen los errores.",
            "Evaluar",
        )
        processed = ensure_preprocessed(df, target)
        model_pack = st.session_state.get("model_pack")
        if not model_pack:
            st.info("Primero entrena los modelos en la seccion Entrenamiento.")
            return
        results = model_pack["results"]
        best_name = model_pack["best_model_name"]
        primary_metric = st.session_state.get("primary_metric", "F1-score")
        best_value = results.iloc[0][primary_metric] if primary_metric in results.columns else results.iloc[0]["F1-score"]
        st.info(f"El mejor modelo se selecciono por {primary_metric} y obtuvo {best_value:.3f} en la particion de validacion.")
        render_selected_model_card(results, best_name, primary_metric)
        st.subheader("Tabla comparativa final")
        st.dataframe(results.style.format(precision=4), use_container_width=True)
        st.plotly_chart(metrics_bar(results), use_container_width=True)
        st.caption("Para tamizaje puede priorizarse Sensibilidad/Recall. Para balance general, F1 resume precision positiva y sensibilidad.")
        roc_fig = roc_bar(results)
        if roc_fig is not None:
            st.plotly_chart(roc_fig, use_container_width=True)
            insight("ROC-AUC resume la capacidad de separar clases cuando el modelo entrega probabilidades o puntajes.")
        st.plotly_chart(confusion_heatmap(model_pack["confusion"][best_name], processed["class_names"], f"Matriz de confusion - {best_name}"), use_container_width=True)
        st.caption("Falso negativo: caso positivo clasificado como control. Falso positivo: control clasificado como caso positivo.")
        st.plotly_chart(time_bar(results), use_container_width=True)
        st.caption("El tiempo de entrenamiento ayuda a comparar desempeno y costo computacional.")
        confirm_and_continue(
            "Evaluacion",
            "Confirmar evaluacion y continuar",
            enabled=model_pack is not None,
        )

    elif selected_section == "Metodologia y limitaciones":
        page_header(
            "Metodologia y limitaciones",
            "Detalles tecnicos, supuestos, transformaciones y riesgos metodologicos quedan aqui para no competir con el flujo principal.",
            "Documentar",
        )
        processed = ensure_preprocessed(df, target)
        model_pack = st.session_state.get("model_pack")
        identifier_cols = detect_identifier_columns(df, target)
        if identifier_cols:
            st.warning(
                "Se detectaron identificadores repetibles o unicos: "
                + ", ".join(identifier_cols)
                + ". La columna se excluye del modelo para reducir fuga de informacion. Una mejora futura recomendada es validacion agrupada por persona."
            )
        with st.expander("Transformaciones aplicadas", expanded=True):
            st.dataframe(processed_comparison(processed), use_container_width=True, hide_index=True)
        with st.expander("Versiones y librerias"):
            import sklearn
            st.write(f"Streamlit: {st.__version__}")
            st.write(f"scikit-learn: {sklearn.__version__}")
            st.write(f"Pandas: {pd.__version__}")
            try:
                import pycaret
                st.write(f"PyCaret: {pycaret.__version__}")
            except Exception:
                st.write("PyCaret: no instalado en este entorno. El flujo activo usa scikit-learn.")
        with st.expander("Resultados e interpretabilidad"):
            if model_pack:
                results = model_pack["results"]
                best_name = model_pack["best_model_name"]
                best_model = model_pack["models"][best_name]
                st.write(f"Modelo actual seleccionado por {st.session_state.get('primary_metric', 'F1-score')}: **{best_name}**")
                st.dataframe(results.style.format(precision=4), use_container_width=True)
                importance = feature_importance(best_model, processed["feature_names"])
                if importance is None or importance.empty:
                    st.info("El modelo no ofrece importancia nativa; se calcula permutation importance sobre el conjunto de test.")
                    with st.spinner("Calculando importancia por permutacion..."):
                        importance = permutation_feature_importance(
                            best_name,
                            best_model,
                            processed["X_test"],
                            processed["y_test"],
                            processed["feature_names"],
                            scoring_for_metric(st.session_state.get("primary_metric", "F1-score")),
                        )
                st.dataframe(importance.style.format(precision=5), use_container_width=True, hide_index=True)
                if not importance.empty:
                    st.plotly_chart(
                        px.bar(
                            importance.sort_values("Importancia", ascending=True),
                            x="Importancia",
                            y="Variable",
                            color="Metodo",
                            orientation="h",
                            title="Variables mas influyentes del modelo seleccionado",
                        ),
                        use_container_width=True,
                    )
            else:
                st.info("Entrena modelos para registrar resultados en esta seccion.")
        clinical_notice(
            "Limitaciones: muestra pequena, posible dependencia entre grabaciones de una misma persona, generalizacion limitada y ausencia de validacion clinica externa."
        )

    elif selected_section == "Prediccion":
        page_header(
            "Prediccion",
            "Aplica el modelo entrenado a un registro o a un CSV compatible usando exactamente el mismo pipeline de preparacion.",
            "Predecir",
        )
        processed = ensure_preprocessed(df, target)
        model_pack = st.session_state.get("model_pack")
        if model_pack and not st.session_state.get("flow_completed"):
            complete_page("Prediccion")
            request_scroll_top()
            st.rerun()
        prediction_controls(processed, model_pack)

    elif selected_section == "Conclusiones":
        hero("Conclusiones", "Resumen del pipeline completo de Ingenieria de Datos.")
        processed = ensure_preprocessed(df, target)
        model_pack = st.session_state.get("model_pack")
        st.write(
            "Primero se reciben datos crudos. Luego se evalua su calidad mediante faltantes, duplicados, tipos y balance de clases. "
            "Despues se limpian y transforman para convertirlos en una matriz numerica usable por modelos de clasificacion. "
            "Finalmente se entrenan modelos, se comparan metricas y se interpretan resultados."
        )
        st.subheader("Transformaciones aplicadas")
        st.write(", ".join(processed["transformations"]) if processed["transformations"] else "Sin transformaciones registradas.")
        if model_pack:
            best = model_pack["best_model_name"]
            row = model_pack["results"].iloc[0]
            st.write(
                f"El mejor modelo entrenado fue **{best}**, con F1-score **{row['F1-score']:.3f}**. "
                "La metrica mas importante para esta presentacion es F1-score, complementada con recall por el contexto biomedico."
            )
        else:
            st.info("Aun no hay modelos entrenados en esta sesion.")
        callout(
            "Este proyecto representa un pipeline completo: dato crudo, calidad del dato, preprocesamiento, "
            "visualizacion, entrenamiento, evaluacion, interpretacion y valor del dato procesado."
        )


if __name__ == "__main__":
    main()

