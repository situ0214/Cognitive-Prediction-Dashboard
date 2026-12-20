from pathlib import Path
import logging
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F


# Matplotlib prints a harmless notice when a preferred serif font is not installed.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = APP_DIR / "Best_performing_CNN_model.pth"

CSV_FILES = {
    "Training history – Experiment 1": APP_DIR / "training_history_e01.csv",
    "Training history – Experiment 2": APP_DIR / "training_history_e02.csv",
    "Internal validation – Experiment 1": APP_DIR / "internal_validation_results_e01.csv",
    "Internal validation – Experiment 2": APP_DIR / "internal_validation_results_e02.csv",
    "Cross-dataset validation – Experiment 1": APP_DIR / "cross_dataset_validation_results_e01.csv",
    "Cross-dataset validation – Experiment 2": APP_DIR / "cross_dataset_validation_results_e02.csv",
    "Metrics – Experiment 1": APP_DIR / "metrics_e01.csv",
    "Metrics – Experiment 2": APP_DIR / "metrics_e02.csv",
}

# Replace this with the URL of your actual GitHub repository.
GITHUB_URL = "https://github.com/YOUR_USERNAME/YOUR_REPOSITORY"

OASIS1_URL = "https://sites.wustl.edu/oasisbrains/home/oasis-1/"
OASIS2_URL = "https://sites.wustl.edu/oasisbrains/home/oasis-2/"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. PAGE CONFIGURATION AND STYLING
# The visual language (EB Garamond / Perpetua typography, warm paper
# palette, hairline separators, pill buttons, light and dark themes)
# follows the portfolio at https://situ0214.github.io/Portfolio/
# ============================================================

st.set_page_config(
    page_title="Brain MRI-Based Cognitive Decline Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

LIGHT = {
    "paper": "#f6f3ec", "paper_alt": "#eee9de", "ink": "#17150f", "text": "#2a2720",
    "muted": "#7b7569", "accent": "#2d4b85", "panel": "#ffffff", "link": "#7b94c9",
    "line": "rgba(70, 58, 34, .17)", "hover": "rgba(70, 58, 34, .06)",
    "glow_a": "rgba(45, 75, 133, .11)", "glow_b": "rgba(190, 150, 90, .16)",
    "scheme": "light",
    # Solid colours used by Matplotlib.
    "grid": "#d6d0c2",
    "series": ["#2d4b85", "#b8863b", "#5f8a6b", "#a2483b", "#7a6aa6", "#4b8c9c"],
    "good": "#4f8a62", "warn": "#b8863b",
}
DARK = {
    "paper": "#12151b", "paper_alt": "#171b23", "ink": "#f3efe7", "text": "#d8d3c8",
    "muted": "#9b968b", "accent": "#8fb0f0", "panel": "#1b2029", "link": "#8fb0f0",
    "line": "rgba(236, 226, 206, .14)", "hover": "rgba(236, 226, 206, .08)",
    "glow_a": "rgba(143, 176, 240, .2)", "glow_b": "rgba(214, 172, 104, .13)",
    "scheme": "dark",
    "grid": "#343944",
    "series": ["#8fb0f0", "#d6ac68", "#8fc4a0", "#e08a7c", "#b3a4e0", "#7cc4d4"],
    "good": "#8fc4a0", "warn": "#d6ac68",
}

# The toggle widget lives in the sidebar; its value is already in session state
# when the script reruns, so the theme can be chosen before anything is drawn.
IS_DARK = bool(st.session_state.get("dark_mode", False))
PALETTE = DARK if IS_DARK else LIGHT

STYLE_STATIC = """
html { scroll-behavior: smooth; }
[data-testid="stMain"], section.main { scroll-behavior: smooth; }

.stApp {
    background: var(--paper);
    color: var(--text);
    font-family: var(--body);
    font-size: 1.05rem;
    line-height: 1.7;
    -webkit-font-smoothing: antialiased;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * {
    font-family: var(--body) !important;
}
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded {
    font-family: "Material Symbols Rounded" !important;
}
.stApp p, .stApp li { color: var(--text); }
::selection { background: rgba(45, 75, 133, .18); }

/* soft drifting glow, as on the portfolio home page */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(34rem 34rem at -4rem 0rem, var(--glow-a), transparent 65%),
        radial-gradient(30rem 30rem at calc(100% + 3rem) 14rem, var(--glow-b), transparent 65%);
    animation: drift 26s ease-in-out infinite alternate;
}
@keyframes drift { to { transform: translate(2.5rem, 2rem) scale(1.06); } }
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
    position: relative;
    z-index: 1;
    background: transparent !important;
}

/* Streamlit chrome */
[data-testid="stHeader"] { background: transparent; pointer-events: none; }
[data-testid="stHeader"] button, [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { pointer-events: auto; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
.block-container {
    max-width: 72rem !important;
    padding: 0 clamp(1.25rem, 4vw, 2.5rem) 3rem !important;
}
[data-testid="stVerticalBlock"] { gap: 0.75rem; }

/* sidebar */
[data-testid="stSidebar"] {
    background: var(--paper-alt);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
[data-testid="stSidebar"] hr { margin: 1.1rem 0; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted); }
[data-testid="stSidebar"] label p { color: var(--text); font-size: .95rem; }
.side-brand {
    margin: 0 0 .4rem;
    font-family: var(--name-font) !important;
    font-size: 1.55rem;
    line-height: 1.2;
    color: var(--ink);
}
.side-h {
    margin: 0 0 .35rem;
    font-size: .78rem;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: var(--muted);
}
.side-list { margin: 0; padding: 0; list-style: none; }
.side-list li {
    position: relative;
    padding: .5rem 0 .5rem 1.1rem;
    border-top: 1px solid var(--line);
    font-size: .98rem;
    line-height: 1.5;
}
.side-list li:last-child { border-bottom: 1px solid var(--line); }
.side-list li::before {
    content: "";
    position: absolute; left: 0; top: 1.05em;
    width: 5px; height: 5px; border-radius: 50%;
    background: var(--accent);
}
.side-list b { font-weight: 600; color: var(--ink); }

/* links */
a, [data-testid="stMarkdownContainer"] a {
    color: var(--link) !important;
    text-decoration: underline;
    text-decoration-color: rgba(123, 148, 201, .6);
    text-decoration-thickness: 1px;
    text-underline-offset: .22em;
    transition: color .2s ease, text-decoration-color .2s ease;
}
a:hover, [data-testid="stMarkdownContainer"] a:hover { color: var(--accent) !important; text-decoration-color: currentColor; }

/* rules and separators */
[data-testid="stMarkdownContainer"] hr { border: 0; border-top: 1px solid var(--line); margin: 1.25rem 0; }
.divider-line { height: 1px; margin: 1.75rem 0; border: 0; background: var(--line); }

/* navigation bar */
.navbar { border-bottom: 1px solid var(--line); margin-bottom: 0; }
.nav-inner { min-height: 4rem; display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 0; }
.brand {
    margin-right: 2.5rem;
    font-family: var(--name-font) !important;
    font-size: 1.5rem;
    letter-spacing: .01em;
    color: var(--ink) !important;
    text-decoration: none !important;
    white-space: nowrap;
}
.nav-links { display: flex; gap: 1.75rem; }
.nav-links a {
    padding: .4rem 0;
    font-size: 1rem;
    letter-spacing: .01em;
    color: var(--muted) !important;
    text-decoration: none !important;
    border-bottom: 2px solid transparent;
    transition: color .2s ease, border-color .2s ease;
}
.nav-links a:hover { color: var(--ink) !important; border-bottom-color: var(--accent); }
.header-icons { display: flex; align-items: center; gap: .1rem; margin-left: auto; }
.header-icons a, .footer-icons a {
    display: grid; place-items: center;
    width: 2.1rem; height: 2.1rem;
    border-radius: 4px;
    color: var(--muted) !important;
    text-decoration: none !important;
    transition: color .2s ease, background .2s ease;
}
.header-icons a:hover, .footer-icons a:hover { color: var(--accent) !important; background: var(--hover); }
.header-icons svg, .footer-icons svg { width: 1.05rem; height: 1.05rem; display: block; fill: currentColor; }

/* hero */
.eyebrow { margin: 0 0 1.25rem; font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.hero-title {
    margin: 0;
    font-family: var(--name-font) !important;
    font-size: clamp(2.3rem, 4.2vw, 3.3rem);
    font-weight: 400;
    line-height: 1.04;
    letter-spacing: -.02em;
    color: var(--ink);
}
.hero-title em { display: block; font-style: italic; color: var(--accent); }
.hero-sub { margin: 1.1rem 0 0; max-width: 38rem; font-size: 1.15rem; line-height: 1.6; color: var(--muted); }

.skills { display: flex; flex-wrap: wrap; gap: .4rem; margin: 1.5rem 0 0; padding: 0; list-style: none; }
.badge {
    display: inline-flex; height: 1.6rem; overflow: hidden; border-radius: 2px;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif !important;
    font-size: .6rem; font-weight: 600; letter-spacing: .09em; line-height: 1;
    text-transform: uppercase; color: #fff; transition: transform .25s ease;
}
.badge:hover { transform: translateY(-2px); }
.badge .k, .badge .v { display: flex; align-items: center; padding: 0 .65rem; white-space: nowrap; color: #fff; font-family: inherit !important; }
.badge .k { background: #444d56; }
.badge .v { background: var(--c); }

.side-title { margin: 0 0 .25rem; font-size: 1.45rem; font-weight: 400; line-height: 1.2; letter-spacing: -.005em; color: var(--ink); }
.prose p {
    margin: 0 0 1.1rem;
    max-width: 38rem;
    font-size: 1.1rem;
    line-height: 1.85;
    letter-spacing: .015em;
    text-align: justify;
    hyphens: auto;
    -webkit-hyphens: auto;
}
.prose p:last-child { margin-bottom: 0; }
.prose b, .prose strong, .entry-text b { font-weight: 600; color: var(--ink); }
.note {
    margin-top: 1.5rem;
    padding: .9rem 1.1rem;
    border-left: 2px solid var(--accent);
    background: linear-gradient(90deg, var(--hover), transparent 90%);
    font-size: 1rem;
    line-height: 1.65;
    color: var(--text);
}
.note b { color: var(--ink); font-weight: 600; }

/* input panel (the "thought to share" position) */
.input-label { margin: 0 0 .6rem; font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.input-title { margin: 0 0 .6rem; font-size: 1.45rem; font-weight: 400; line-height: 1.2; color: var(--ink); }
.input-text { margin: 0 0 .9rem; font-size: .98rem; line-height: 1.6; color: var(--muted); text-align: justify; hyphens: auto; }
.input-text code, .prose code, .entry-text code, .section-intro code {
    font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace !important;
    font-size: .82em; padding: .05rem .35rem; border: 1px solid var(--line); border-radius: 3px;
    background: var(--hover); color: var(--ink);
}
.field-label { margin: .2rem 0 .35rem; font-size: .72rem; letter-spacing: .13em; text-transform: uppercase; color: var(--muted); }

/* section headings */
.section-head { margin: 0 0 1.5rem; }
.section-head h2 {
    margin: 0;
    font-family: var(--name-font) !important;
    font-size: clamp(1.9rem, 3.6vw, 2.5rem);
    font-weight: 400;
    line-height: 1.08;
    letter-spacing: -.02em;
    color: var(--ink);
}
.section-head::after { content: ""; display: block; width: 3rem; height: 2px; margin-top: 1rem; background: var(--accent); }
.section-intro { max-width: 46rem; margin: 0 0 1.5rem; font-size: 1.08rem; line-height: 1.8; letter-spacing: .015em; text-align: justify; hyphens: auto; color: var(--text); }
.group-title { margin: 2rem 0 .9rem; font-size: 1.4rem; font-weight: 400; line-height: 1.2; letter-spacing: -.005em; color: var(--ink); }
.sub-title { margin: 0 0 .5rem; font-size: 1.1rem; font-weight: 400; line-height: 1.35; color: var(--ink); }
.row-label { margin: 1.5rem 0 .6rem; font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.caption { margin: .6rem 0 0; max-width: 46rem; font-size: .92rem; line-height: 1.6; color: var(--muted); }

/* entries (ruled list, as on the portfolio) */
.entry { padding: 1.25rem 0 1.4rem; border-top: 1px solid var(--line); transition: background .35s ease; }
.entry:last-child { border-bottom: 1px solid var(--line); }
.entry:hover { background: linear-gradient(90deg, var(--hover), transparent 85%); }
.entry-meta { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: .25rem 1rem; }
.entry-label { font-size: .8rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.entry-date { font-size: .95rem; letter-spacing: .03em; color: var(--muted); white-space: nowrap; }
.entry-title { margin: .4rem 0 .55rem; font-size: 1.3rem; font-weight: 400; line-height: 1.35; color: var(--ink); }
.entry-text { margin: 0; max-width: 46rem; font-size: 1.05rem; line-height: 1.8; letter-spacing: .015em; text-align: justify; hyphens: auto; color: var(--text); }
.entry-text + .entry-text { margin-top: .9rem; }

/* prediction output */
.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.stat { padding: 1rem 1rem 1rem 0; }
.stat + .stat { padding-left: 1rem; border-left: 1px solid var(--line); }
.stat-label { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.stat-value { margin-top: .2rem; font-family: var(--name-font) !important; font-size: 1.9rem; line-height: 1.15; color: var(--ink); }
.result { margin-top: 1.1rem; padding: .95rem 1.1rem; border: 1px solid var(--line); border-left-width: 3px; border-radius: 4px; background: var(--panel); }
.result.normal { border-left-color: var(--good); }
.result.positive { border-left-color: var(--warn); }
.result b { font-weight: 600; color: var(--ink); }

/* inputs */
[data-baseweb="tab-list"] { gap: 1.25rem; background: transparent; }
button[data-baseweb="tab"] { background: transparent; padding: .45rem 0; height: auto; }
button[data-baseweb="tab"] p { font-size: .95rem; color: var(--muted); }
button[data-baseweb="tab"][aria-selected="true"] p, button[data-baseweb="tab"]:hover p { color: var(--ink); }
[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 2px; }
[data-baseweb="tab-border"] { background-color: var(--line) !important; }
[data-baseweb="tab-panel"] { padding-top: 1rem; }

[data-testid="stFileUploaderDropzone"] {
    background: var(--panel);
    border: 1px dashed var(--line);
    border-radius: 6px;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button {
    border: 1px solid var(--ink);
    border-radius: 999px;
    background: transparent;
    color: var(--ink) !important;
}
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--hover); }
[data-testid="stFileUploaderFile"] *, [data-testid="stFileUploaderFileName"] { color: var(--text) !important; }
[data-testid="stWidgetLabel"] p { color: var(--muted); font-size: .85rem; letter-spacing: .06em; }
[data-testid="stImageCaption"], [data-testid="stCaptionContainer"] { color: var(--muted); font-size: .82rem; }

.stButton > button, .stDownloadButton > button {
    padding: .4rem 1.1rem;
    border: 1px solid var(--ink) !important;
    border-radius: 999px;
    background: linear-gradient(var(--ink), var(--ink)) no-repeat left center / 0% 100% !important;
    color: var(--ink);
    transition: background-size .4s cubic-bezier(.2, .7, .2, 1), color .4s ease;
}
.stButton > button p, .stDownloadButton > button p { color: inherit !important; font-size: .92rem; }
.stButton > button:hover, .stButton > button:focus-visible,
.stDownloadButton > button:hover, .stDownloadButton > button:focus-visible {
    background-size: 100% 100% !important;
    color: var(--paper) !important;
    outline: none;
}

[data-testid="stAlert"] { background: var(--panel); border: 1px solid var(--line); border-radius: 4px; }
[data-testid="stAlert"] * { color: var(--text) !important; }
[data-testid="stSpinner"] * { color: var(--muted) !important; }

/* tables rendered from CSV files */
.table-wrap { overflow: auto; margin: .25rem 0 1rem; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.data-table { width: 100%; border-collapse: collapse; font-size: .86rem; }
.data-table th {
    position: sticky; top: 0;
    padding: .55rem .75rem;
    background: var(--paper);
    border-bottom: 1px solid var(--line);
    font-size: .7rem; font-weight: 500; letter-spacing: .1em; text-align: left; text-transform: uppercase;
    color: var(--muted);
}
.data-table td { padding: .4rem .75rem; border-bottom: 1px solid var(--line); white-space: nowrap; color: var(--text); }
.data-table tr:last-child td { border-bottom: 0; }
.data-table tbody tr:hover td { background: var(--hover); }

/* "next section" rows */
.next {
    display: flex; align-items: baseline; gap: 1rem;
    margin-top: 3rem; padding: 1.25rem 0;
    border-top: 1px solid var(--line);
    text-decoration: none !important;
    color: inherit !important;
}
.next-label { font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.next-name { flex: 1; font-family: var(--name-font) !important; font-size: clamp(1.5rem, 3vw, 2rem); line-height: 1.1; letter-spacing: -.01em; color: var(--ink); transition: color .2s ease; }
.next-arrow { margin-left: auto; font-size: 1.5rem; line-height: 1; color: var(--accent); transition: transform .2s ease; animation: nudge 2.4s ease-in-out infinite; }
.next:hover .next-name { color: var(--accent); }
.next:hover .next-arrow { transform: translateY(4px); animation: none; }
.next.up .next-arrow { animation-name: nudge-up; }
.next.up:hover .next-arrow { transform: translateY(-4px); }
@keyframes nudge { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(5px); } }
@keyframes nudge-up { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }

/* footer */
.site-footer { margin-top: 2.5rem; border-top: 1px solid var(--line); }
.footer-inner { min-height: 4rem; padding: .75rem 0; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .5rem 2rem; color: var(--muted); }
.footer-inner b { font-weight: 500; color: var(--ink); }
.footer-inner span { font-size: .92rem; }
.footer-icons { display: flex; align-items: center; gap: .1rem; }
.disclaimer { margin: 0; padding-bottom: 1rem; font-size: .85rem; line-height: 1.6; color: var(--muted); }

@media (prefers-reduced-motion: reduce) {
    .stApp::before, .next-arrow { animation: none; }
    html, [data-testid="stMain"], section.main { scroll-behavior: auto; }
}
@media (max-width: 900px) {
    .stats { grid-template-columns: 1fr; }
    .stat + .stat { padding-left: 0; border-left: 0; border-top: 1px solid var(--line); }
    .nav-links { gap: 1.1rem; }
    .brand { margin-right: 1.25rem; font-size: 1.3rem; }
}
"""


def build_style(p):
    root = f"""
    :root {{
        --paper: {p['paper']}; --paper-alt: {p['paper_alt']}; --ink: {p['ink']}; --text: {p['text']};
        --muted: {p['muted']}; --accent: {p['accent']}; --panel: {p['panel']}; --link: {p['link']};
        --line: {p['line']}; --hover: {p['hover']};
        --glow-a: {p['glow_a']}; --glow-b: {p['glow_b']};
        --good: {p['good']}; --warn: {p['warn']};
        color-scheme: {p['scheme']};
        --name-font: "Footlight MT Light", "Footlight MT", "EB Garamond", Georgia, serif;
        --body: Perpetua, "EB Garamond", "Palatino Linotype", "Book Antiqua", Georgia, serif;
    }}
    """
    font_import = (
        "@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:"
        "ital,wght@0,400;0,500;0,600;1,400&display=swap');"
    )
    return f"<style>{font_import}{root}{STYLE_STATIC}</style>"


st.markdown(build_style(PALETTE), unsafe_allow_html=True)


# Matplotlib follows the same palette, so the figures sit naturally on the page.
def apply_plot_theme(p):
    plt.rcParams.update(
        {
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
            "font.family": "serif",
            "font.serif": ["EB Garamond", "Palatino Linotype", "Book Antiqua", "Georgia", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.5,
            "axes.titlecolor": p["ink"],
            "axes.labelcolor": p["muted"],
            "axes.edgecolor": p["grid"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": p["grid"],
            "xtick.color": p["muted"],
            "ytick.color": p["muted"],
            "text.color": p["text"],
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "axes.prop_cycle": plt.cycler(color=p["series"]),
        }
    )


apply_plot_theme(PALETTE)


# ============================================================
# 3. SMALL UI HELPERS
# ============================================================

def html(markup):
    """Render an HTML block (collapsed to one line so Markdown never reinterprets it)."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def call_stretch(fn, *args, **kwargs):
    """Full-width widget that works on both older and newer Streamlit releases."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


def show_fig(fig):
    call_stretch(st.pyplot, fig)
    plt.close(fig)


def render_table(df, max_height="16rem"):
    table = df.to_html(
        index=False,
        classes="data-table",
        border=0,
        na_rep="–",
        float_format=lambda v: f"{v:.4f}",
    )
    table = "".join(line.strip() for line in table.splitlines())
    st.markdown(
        f'<div class="table-wrap" style="max-height:{max_height}">{table}</div>',
        unsafe_allow_html=True,
    )


def next_link(name, href, label="Next", up=False):
    arrow = "↑" if up else "↓"
    html(
        f"""
        <a class="next{' up' if up else ''}" href="{href}">
            <span class="next-label">{label}</span>
            <span class="next-name">{name}</span>
            <span class="next-arrow">{arrow}</span>
        </a>
        """
    )


def section_head(title):
    html(f'<div class="section-head"><h2>{title}</h2></div>')


GITHUB_ICON = (
    '<svg viewBox="0 0 24 24"><path d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.34-3.37-1.34'
    "-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.89 1.53 2.34 1.09 2.91.83.09-.65.35-1.09"
    ".63-1.34-2.22-.25-4.55-1.11-4.55-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02a9.5 9.5 0 0 1 5 0"
    "c1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.69-4.57 4.94.36.31.68.92.68 1.85"
    'v2.74c0 .27.18.58.69.48A10 10 0 0 0 12 2z"/></svg>'
)


# ============================================================
# 4. MODEL ARCHITECTURE
# Must match the architecture used to create the checkpoint.
# ============================================================

class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.adaptive_pool(x)
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


@st.cache_resource(show_spinner="Loading the trained CNN model...")
def load_model(model_path_string):
    model_path = Path(model_path_string)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. "
            "Place Best_performing_CNN_model.pth in the same folder as app.py."
        )

    model = CNNModel().to(DEVICE)

    # weights_only=True is safer for state-dict checkpoints.
    try:
        checkpoint = torch.load(
            model_path, map_location=DEVICE, weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(model_path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise ValueError("The checkpoint does not contain a recognised state dictionary.")

    # Remove a possible DataParallel prefix.
    cleaned_state = {}
    for key, value in state_dict.items():
        cleaned_state[key.replace("module.", "", 1)] = value

    model.load_state_dict(cleaned_state, strict=True)
    model.eval()
    return model


# ============================================================
# 5. DATA AND INPUT PREPROCESSING
# ============================================================

def load_csv(path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return None


def clean_column_name(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_column(df, terms):
    for col in df.columns:
        name = clean_column_name(col)
        if any(term in name for term in terms):
            return col
    return None


def image_to_tensor(image):
    """Convert one uploaded image to a single-channel 224x224 tensor."""
    image = image.convert("L")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def load_image_uploads(uploaded_files):
    if len(uploaded_files) != 10:
        raise ValueError(f"Please upload exactly 10 MRI slices. You selected {len(uploaded_files)}.")

    tensors = []
    for file in uploaded_files:
        image = Image.open(file)
        tensors.append(image_to_tensor(image))
    return torch.stack(tensors, dim=0)


def load_pt_upload(uploaded_file):
    # Load onto CPU first. A .pt upload should contain only one participant's 10 slices.
    try:
        data = torch.load(uploaded_file, map_location="cpu", weights_only=True)
    except TypeError:
        uploaded_file.seek(0)
        data = torch.load(uploaded_file, map_location="cpu")

    if isinstance(data, dict):
        for key in ("images", "data", "X", "tensor"):
            if key in data:
                data = data[key]
                break

    if not torch.is_tensor(data):
        raise ValueError("The .pt file must contain a PyTorch tensor, or a dictionary with an images/data/X/tensor entry.")

    data = data.float()

    # Accepted shapes: [10, 1, 224, 224] or [10, 224, 224].
    if data.ndim == 3 and data.shape[0] == 10:
        data = data.unsqueeze(1)

    if data.ndim != 4 or data.shape[0] != 10 or data.shape[1] != 1:
        raise ValueError(
            f"Expected tensor shape [10, 1, 224, 224] (or [10, 224, 224]); received {tuple(data.shape)}."
        )

    if tuple(data.shape[-2:]) != (224, 224):
        data = F.interpolate(data, size=(224, 224), mode="bilinear", align_corners=False)

    if not torch.isfinite(data).all():
        raise ValueError("The tensor contains NaN or infinite values.")

    # Do not automatically rescale .pt data: it should use the same preprocessing as training.
    return data


def predict_participant(model, slice_tensor):
    if slice_tensor.shape != (10, 1, 224, 224):
        raise ValueError(f"Unexpected input shape: {tuple(slice_tensor.shape)}")

    slice_tensor = slice_tensor.to(DEVICE)
    with torch.no_grad():
        logits = model(slice_tensor)
        probabilities = torch.softmax(logits, dim=1)
        participant_probabilities = probabilities.mean(dim=0)

    predicted_class = int(torch.argmax(participant_probabilities).item())
    confidence = float(participant_probabilities[predicted_class].item())
    return predicted_class, confidence, participant_probabilities.cpu().numpy()


# ============================================================
# 6. CSV-DRIVEN EXPERIMENT FIGURES
# ============================================================

def numeric_columns(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def plot_training_history(df, experiment_name):
    epoch_col = find_column(df, ["epoch"])
    if epoch_col is None:
        epoch_values = np.arange(1, len(df) + 1)
    else:
        epoch_values = pd.to_numeric(df[epoch_col], errors="coerce")

    acc_cols = [c for c in df.columns if "acc" in clean_column_name(c)]
    loss_cols = [c for c in df.columns if "loss" in clean_column_name(c)]

    if not acc_cols and not loss_cols:
        st.info(f"No recognisable accuracy or loss columns were found in {experiment_name}.")
        render_table(df)
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))

    for col in acc_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        axes[0].plot(epoch_values, values, marker="o", markersize=3, linewidth=1.8, label=str(col))

    axes[0].set_title("Training / validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.45)
    if acc_cols:
        axes[0].legend()

    for col in loss_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        axes[1].plot(epoch_values, values, marker="o", markersize=3, linewidth=1.8, label=str(col))

    axes[1].set_title("Training / validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.45)
    if loss_cols:
        axes[1].legend()

    fig.tight_layout()
    show_fig(fig)


def plot_metric_comparison(df1, df2):
    if df1 is None and df2 is None:
        st.info("The metrics CSV files were not found.")
        return

    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    records = []

    for exp, df in [("Experiment 1", df1), ("Experiment 2", df2)]:
        if df is None or df.empty:
            continue

        # Support a wide table where metric names are columns.
        normalized = {clean_column_name(c): c for c in df.columns}
        row = df.iloc[0]
        for metric in metric_names:
            matching = [c for key, c in normalized.items() if metric in key]
            if matching:
                val = pd.to_numeric(pd.Series([row[matching[0]]]), errors="coerce").iloc[0]
                if pd.notna(val):
                    records.append({"Experiment": exp, "Metric": metric.replace("_", " ").upper(), "Value": float(val)})

        # Support a long table with a metric/name column and a value column.
        if not any(r["Experiment"] == exp for r in records):
            metric_col = find_column(df, ["metric", "measure"])
            value_col = find_column(df, ["value", "score", "result"])
            if metric_col and value_col:
                for _, r in df.iterrows():
                    metric = clean_column_name(r[metric_col])
                    val = pd.to_numeric(pd.Series([r[value_col]]), errors="coerce").iloc[0]
                    if any(m in metric for m in metric_names) and pd.notna(val):
                        records.append({
                            "Experiment": exp,
                            "Metric": str(r[metric_col]),
                            "Value": float(val),
                        })

    if not records:
        st.info("The metrics files do not have recognisable metric columns. Their contents are shown below.")
        if df1 is not None:
            html('<p class="sub-title">Experiment 1</p>')
            render_table(df1)
        if df2 is not None:
            html('<p class="sub-title">Experiment 2</p>')
            render_table(df2)
        return

    plot_df = pd.DataFrame(records)
    pivot = plot_df.pivot_table(index="Metric", columns="Experiment", values="Value", aggfunc="first")
    fig, ax = plt.subplots(figsize=(10, 3.7))
    pivot.plot(kind="bar", ax=ax, width=0.72)
    ax.set_title("Metric comparison across reciprocal experiments")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, max(1.0, float(plot_df["Value"].max()) * 1.12))
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(title="")
    plt.xticks(rotation=0)
    fig.tight_layout()
    show_fig(fig)


def plot_validation_results(df, title):
    if df is None or df.empty:
        st.info(f"{title}: CSV file not found or empty.")
        return

    # Prefer a compact table when the CSV already contains participant-level rows.
    render_table(df)

    # If participant-level true labels and predicted probabilities are present,
    # generate a genuine ROC curve from the supplied CSV data.
    true_col = find_column(df, ["true_label", "actual_label", "y_true", "ground_truth", "actual"])
    prob_col = find_column(df, ["probability", "prob_class_1", "positive_probability", "score_class_1", "y_score"])
    if true_col and prob_col:
        try:
            from sklearn.metrics import roc_curve, roc_auc_score
            y_true = pd.to_numeric(df[true_col], errors="coerce")
            y_score = pd.to_numeric(df[prob_col], errors="coerce")
            valid = y_true.notna() & y_score.notna()
            y_true = y_true[valid].astype(int)
            y_score = y_score[valid].astype(float)
            if y_true.nunique() == 2:
                fpr, tpr, _ = roc_curve(y_true, y_score)
                auc_value = roc_auc_score(y_true, y_score)
                fig, ax = plt.subplots(figsize=(5.4, 3.5))
                ax.plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {auc_value:.3f}")
                ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=PALETTE["grid"])
                ax.set_title(f"{title} — ROC curve")
                ax.set_xlabel("False positive rate")
                ax.set_ylabel("True positive rate")
                ax.legend(loc="lower right")
                ax.grid(alpha=0.4)
                fig.tight_layout()
                show_fig(fig)
        except Exception as exc:
            st.caption(f"ROC curve was not generated: {exc}")

    num_cols = numeric_columns(df)
    if not num_cols:
        st.caption("No numeric columns were available for a statistical plot.")
        return

    # If a metric/score/value column exists, plot it against a category column.
    value_col = find_column(df, ["value", "score", "accuracy", "precision", "recall", "f1", "auc"])
    category_col = find_column(df, ["metric", "dataset", "split", "experiment", "class", "label"])
    if value_col and category_col and value_col != category_col:
        temp = df[[category_col, value_col]].copy()
        temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
        temp = temp.dropna()
        if 0 < len(temp) <= 30:
            fig, ax = plt.subplots(figsize=(5.4, 3.3))
            ax.bar(temp[category_col].astype(str), temp[value_col])
            ax.set_title(title)
            ax.set_ylabel(str(value_col))
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.4)
            ax.set_axisbelow(True)
            fig.tight_layout()
            show_fig(fig)


def plot_probabilities(probability_df):
    fig, ax = plt.subplots(figsize=(5.4, 2.3))
    labels = probability_df["CDR category"].tolist()
    values = probability_df["Mean predicted probability"].tolist()
    bars = ax.barh(labels, values, color=[PALETTE["series"][0], PALETTE["series"][1]], height=0.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.grid(axis="x", alpha=0.4)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(min(value + 0.02, 0.9), bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    show_fig(fig)


# ============================================================
# 7. LEFT SIDEBAR
# ============================================================

with st.sidebar:
    html('<p class="side-brand">Project Panel</p>')
    st.toggle("Dark mode", key="dark_mode")
    st.markdown("---")

    html('<p class="side-h">Project repository</p>')
    st.markdown(f"[Open GitHub project ↗]({GITHUB_URL})")
    if "YOUR_USERNAME" in GITHUB_URL or "YOUR_REPOSITORY" in GITHUB_URL:
        st.caption("Edit GITHUB_URL in app.py and add your actual repository address.")

    html('<p class="side-h" style="margin-top:1rem">Datasets</p>')
    st.markdown(f"[OASIS-1 dataset website ↗]({OASIS1_URL})")
    st.markdown(f"[OASIS-2 dataset website ↗]({OASIS2_URL})")

    st.markdown("---")
    html('<p class="side-h">Study overview</p>')
    html(
        """
        <ul class="side-list">
            <li><b>Input:</b> 10 selected MRI slices</li>
            <li><b>Model:</b> Convolutional Neural Network</li>
            <li><b>Output:</b> Participant-level CDR category</li>
            <li><b>Experiments:</b> Reciprocal OASIS-1 / OASIS-2 evaluation</li>
        </ul>
        """
    )
    st.markdown("---")
    st.caption("Academic project · MRI-based classification")


# ============================================================
# 8. NAVIGATION BAR
# ============================================================

html(
    f"""
    <header class="navbar">
        <div class="nav-inner">
            <a class="brand" href="#home">Brain MRI Dashboard</a>
            <nav class="nav-links" aria-label="Main">
                <a href="#home">Home</a>
                <a href="#results">Results</a>
                <a href="#about">Experiment</a>
            </nav>
            <div class="header-icons">
                <a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer" aria-label="GitHub" title="GitHub">{GITHUB_ICON}</a>
            </div>
        </div>
    </header>
    <div id="home"></div>
    """
)


# ============================================================
# 9. HOME: INTRODUCTION (LEFT) AND MRI INPUT / PREDICTION (RIGHT)
# ============================================================

st.markdown('<div style="height:2.5rem"></div>', unsafe_allow_html=True)
intro_col, input_col = st.columns([1.15, 0.85], gap="large")

with intro_col:
    html(
        """
        <h1 class="hero-title">Brain MRI-Based Cognitive Decline <em>Prediction System</em></h1>
        <p class="hero-sub">A CNN-based academic project exploring cognitive impairment classification and cross-dataset generalization.</p>
        <ul class="skills" aria-label="Technology">
            <li class="badge" style="--c:#3776AB"><span class="k">Lang</span><span class="v">Python</span></li>
            <li class="badge" style="--c:#013243"><span class="k">Data</span><span class="v">NumPy</span></li>
            <li class="badge" style="--c:#150458"><span class="k">Data</span><span class="v">Pandas</span></li>
            <li class="badge" style="--c:#F7931E"><span class="k">ML</span><span class="v">scikit-learn</span></li>
            <li class="badge" style="--c:#11557C"><span class="k">Viz</span><span class="v">Matplotlib</span></li>
            <li class="badge" style="--c:#EE4C2C"><span class="k">DL</span><span class="v">PyTorch</span></li>
            <li class="badge" style="--c:#FF4B4B"><span class="k">UI</span><span class="v">Streamlit</span></li>
        </ul>
        <hr class="divider-line">
        <h3 class="side-title">Understanding cognitive decline</h3>
        <div class="prose" style="margin-top:.9rem">
            <p>Cognitive decline refers to a reduction in abilities such as memory, thinking, reasoning and everyday
            cognitive functioning. In this project, cognitive status is represented using the Clinical Dementia Rating
            (CDR): <b>CDR = 0</b> is treated as the cognitively normal category, while <b>CDR ≥ 0.5</b> is treated as
            the CDR-positive cognitive impairment category.</p>
            <p>This dashboard uses a trained Convolutional Neural Network (CNN) to analyse structural brain MRI slices
            and estimate the participant-level category. It also presents the statistical results of two reciprocal
            experiments conducted on OASIS-1 and OASIS-2.</p>
        </div>
        <div class="note"><b>Important:</b> this is an academic model demonstration. A CDR-positive prediction is not
        a diagnosis of Alzheimer's disease or any other medical condition.</div>
        """
    )

uploaded_files = None
uploaded_pt = None
prediction = None

with input_col:
    html(
        """
        <p class="input-label">Section 1</p>
        <h3 class="input-title">MRI input and prediction</h3>
        <p class="input-text">Upload <b>exactly 10 MRI slices belonging to one participant</b>, either as ten JPG/JPEG
        images or as a single <code>.pt</code> tensor of shape <code>[10, 1, 224, 224]</code>. Please do not upload
        slices from different participants or the complete dataset tensor.</p>
        <p class="field-label">Select input format</p>
        """
    )

    tab_images, tab_tensor = st.tabs(["Upload 10 JPG/JPEG slices", "Upload one preprocessed .pt tensor"])

    with tab_images:
        uploaded_files = st.file_uploader(
            "Select 10 MRI slice images",
            type=["jpg", "jpeg"],
            accept_multiple_files=True,
            help="Choose exactly 10 slices from the same participant.",
        )
        if uploaded_files:
            st.caption(f"{len(uploaded_files)} file(s) selected. Exactly 10 are required.")
            if len(uploaded_files) == 10:
                preview_cols = st.columns(5)
                for i, file in enumerate(uploaded_files):
                    with preview_cols[i % 5]:
                        preview = Image.open(file)
                        call_stretch(st.image, preview, caption=f"Slice {i + 1}")
                        file.seek(0)
        run_images = call_stretch(
            st.button, "Run participant-level prediction", key="run_images"
        )

    with tab_tensor:
        uploaded_pt = st.file_uploader(
            "Upload one participant-level .pt tensor",
            type=["pt"],
            accept_multiple_files=False,
            help="Expected shape: [10, 1, 224, 224].",
        )
        if uploaded_pt is not None:
            st.caption(f"Selected file: {uploaded_pt.name}")
        run_tensor = call_stretch(
            st.button, "Run participant-level prediction", key="run_tensor"
        )

    if run_images or run_tensor:
        try:
            if run_images:
                if not uploaded_files or len(uploaded_files) != 10:
                    st.error("Please select exactly 10 JPG/JPEG images before running prediction.")
                    slice_tensor = None
                else:
                    slice_tensor = load_image_uploads(uploaded_files)
            else:
                if uploaded_pt is None:
                    st.error("Please upload a .pt tensor before running prediction.")
                    slice_tensor = None
                else:
                    slice_tensor = load_pt_upload(uploaded_pt)

            if slice_tensor is not None:
                model = load_model(str(MODEL_PATH))
                prediction = predict_participant(model, slice_tensor)

        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            st.warning(
                "Check that the checkpoint matches the CNN architecture in this app, "
                "and that the uploaded tensor was prepared using the same preprocessing "
                "as the training data."
            )


# ------------------------------------------------------------
# Prediction output (appears below the home block once a prediction is run)
# ------------------------------------------------------------

if prediction is not None:
    predicted_class, confidence, probabilities = prediction

    html('<hr class="divider-line">')
    html('<h3 class="group-title" style="margin-top:0">Prediction details</h3>')

    predicted_label = (
        "CDR = 0 · Cognitively normal category"
        if predicted_class == 0
        else "CDR ≥ 0.5 · CDR-positive impairment category"
    )
    predicted_short = "CDR = 0" if predicted_class == 0 else "CDR ≥ 0.5"
    result_class = "normal" if predicted_class == 0 else "positive"

    left, right = st.columns([1, 1], gap="large")
    with left:
        html(
            f"""
            <div class="stats">
                <div class="stat"><div class="stat-label">Predicted category</div><div class="stat-value">{predicted_short}</div></div>
                <div class="stat"><div class="stat-label">Prediction confidence</div><div class="stat-value">{confidence * 100:.2f}%</div></div>
                <div class="stat"><div class="stat-label">Slices analysed</div><div class="stat-value">10</div></div>
            </div>
            <div class="result {result_class}"><b>Model output:</b> {predicted_label}</div>
            <p class="caption">The participant-level probabilities are obtained by averaging the class probabilities
            across the 10 uploaded slices. The displayed confidence is the probability assigned to the predicted category.</p>
            """
        )
    with right:
        probability_df = pd.DataFrame(
            {
                "CDR category": ["CDR = 0", "CDR ≥ 0.5"],
                "Mean predicted probability": probabilities,
            }
        )
        html('<p class="sub-title">Mean class probabilities</p>')
        plot_probabilities(probability_df)

next_link("Experimental results", "#results")


# ============================================================
# 10. STATISTICAL RESULTS FROM THE CSV FILES
# ============================================================

html('<div id="results"></div>')
html('<p class="input-label" style="margin-top:2.5rem">Section 2</p>')
section_head("Experimental results and statistical curves")
html(
    """
    <p class="section-intro">The plots and tables below are generated from the CSV files placed beside
    <code>app.py</code>. They summarise the training behaviour, internal validation and reciprocal
    cross-dataset evaluation of the model.</p>
    """
)

history1 = load_csv(CSV_FILES["Training history – Experiment 1"])
history2 = load_csv(CSV_FILES["Training history – Experiment 2"])
internal1 = load_csv(CSV_FILES["Internal validation – Experiment 1"])
internal2 = load_csv(CSV_FILES["Internal validation – Experiment 2"])
cross1 = load_csv(CSV_FILES["Cross-dataset validation – Experiment 1"])
cross2 = load_csv(CSV_FILES["Cross-dataset validation – Experiment 2"])
metrics1 = load_csv(CSV_FILES["Metrics – Experiment 1"])
metrics2 = load_csv(CSV_FILES["Metrics – Experiment 2"])

# --- Training and validation curves: Experiment 1 and Experiment 2 in one row ---
html('<h3 class="group-title" style="margin-top:0">Training and validation curves</h3>')
col_e1, col_e2 = st.columns(2, gap="large")
with col_e1:
    html('<p class="sub-title">Experiment 1 · OASIS-1 training</p>')
    if history1 is not None:
        plot_training_history(history1, "Experiment 1 — OASIS-1 training")
    else:
        st.warning(f"Missing file: {CSV_FILES['Training history – Experiment 1'].name}")
with col_e2:
    html('<p class="sub-title">Experiment 2 · OASIS-2 training</p>')
    if history2 is not None:
        plot_training_history(history2, "Experiment 2 — OASIS-2 training")
    else:
        st.warning(f"Missing file: {CSV_FILES['Training history – Experiment 2'].name}")

html('<hr class="divider-line">')

# --- Internal and cross-dataset validation: both in one row, per experiment ---
html('<h3 class="group-title" style="margin-top:0">Internal and cross-dataset validation results</h3>')

html('<p class="row-label" style="margin-top:.5rem">Experiment 1</p>')
col_int1, col_ext1 = st.columns(2, gap="large")
with col_int1:
    html('<p class="sub-title">Internal validation</p>')
    plot_validation_results(internal1, "Experiment 1 internal validation")
with col_ext1:
    html('<p class="sub-title">Cross-dataset validation · OASIS-1 → OASIS-2</p>')
    plot_validation_results(cross1, "OASIS-1 to OASIS-2")

html('<hr class="divider-line">')

html('<p class="row-label" style="margin-top:0">Experiment 2</p>')
col_int2, col_ext2 = st.columns(2, gap="large")
with col_int2:
    html('<p class="sub-title">Internal validation</p>')
    plot_validation_results(internal2, "Experiment 2 internal validation")
with col_ext2:
    html('<p class="sub-title">Cross-dataset validation · OASIS-2 → OASIS-1</p>')
    plot_validation_results(cross2, "OASIS-2 to OASIS-1")

html('<hr class="divider-line">')

# --- Overall metric comparison ---
html('<h3 class="group-title" style="margin-top:0">Overall performance metric comparison</h3>')
html(
    """
    <p class="section-intro" style="margin-bottom:1rem">This comparison is generated from <code>metrics_e01.csv</code>
    and <code>metrics_e02.csv</code>. The app recognises common metric column names such as accuracy, precision,
    recall, F1 and ROC-AUC.</p>
    """
)
plot_metric_comparison(metrics1, metrics2)

next_link("About the experiment", "#about")


# ============================================================
# 11. EXPERIMENT DESCRIPTION
# ============================================================

html('<div id="about"></div>')
html('<p class="input-label" style="margin-top:2.5rem">Section 3</p>')
section_head("About the experiment")

html(
    """
    <p class="section-intro">Two reciprocal experiments were conducted to examine whether a CNN trained on one OASIS
    dataset could generalise to the other.</p>
    <div class="entry-list">
        <div class="entry">
            <div class="entry-meta"><span class="entry-label">Experiment 1</span><span class="entry-date">OASIS-1 → OASIS-2</span></div>
            <h4 class="entry-title">Experiment 1: OASIS-1 → OASIS-2</h4>
            <p class="entry-text">The CNN was trained on OASIS-1 participants. Its performance was first assessed through
            participant-level internal validation and then evaluated on OASIS-2, which was not used during model training.</p>
        </div>
        <div class="entry">
            <div class="entry-meta"><span class="entry-label">Experiment 2</span><span class="entry-date">OASIS-2 → OASIS-1</span></div>
            <h4 class="entry-title">Experiment 2: OASIS-2 → OASIS-1</h4>
            <p class="entry-text">A separately trained CNN was developed on OASIS-2 and evaluated on OASIS-1. This reverse
            direction offers a second view of cross-dataset generalization.</p>
        </div>
    </div>
    <p class="section-intro" style="margin-top:1.5rem">For participant-level inference, the model processes 10 selected MRI
    slices and averages their predicted class probabilities to obtain a single participant-level prediction. The experiments
    compare accuracy, precision, recall, F1-score and ROC-AUC, where these metrics are available in the supplied result files.</p>
    <h3 class="group-title">Interpretation</h3>
    <p class="section-intro">Differences between the two directions indicate that model performance can depend on the source
    and target datasets. Cross-dataset evaluation is useful for assessing generalization, but it neither updates the model
    weights nor automatically improves accuracy. These results should be read as experimental findings, not as evidence of
    clinical readiness.</p>
    """
)

next_link("", "#home", label="Back to top", up=True)


# ============================================================
# 12. FOOTER
# ============================================================

html(
    f"""
    <div class="site-footer">
        <div class="footer-inner">
            <div>
                <b>Brain MRI-Based Cognitive Decline Prediction System</b><br>
                <span>Academic Project · CNN-Based MRI Classification · OASIS-1 and OASIS-2</span>
            </div>
            <div class="footer-icons">
                <a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer" aria-label="GitHub" title="GitHub">{GITHUB_ICON}</a>
            </div>
        </div>
        <p class="disclaimer">This application is intended for academic demonstration only and is not a
        substitute for professional medical assessment or clinical diagnosis.</p>
    </div>
    """
)
