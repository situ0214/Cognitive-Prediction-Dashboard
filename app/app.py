import base64
import io
from html import escape as html_escape
from datetime import datetime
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

GITHUB_URL = "https://github.com/situ0214/Deep-Learning-Based-Cognitive-Impairment-Classification-A-Comparative-Study-of-OASIS-1-and-OASIS-2"

OASIS1_URL = "https://sites.wustl.edu/oasisbrains/home/oasis-1/"
OASIS2_URL = "https://sites.wustl.edu/oasisbrains/home/oasis-2/"

OWNER_NAME = "Situ Kumar"

# Brain MRI picture shown at the left of the heading. Keep this file in the same folder as app.py.
HERO_IMAGE_NAME = "Screenshot 2026-12-13 164732.png"

# Decorative code-editor background (set SHOW_CODE_BACKGROUND = False to switch it off).
SHOW_CODE_BACKGROUND = True
CODE_BG_OPACITY = 0.32          # 0 = invisible, 1 = full strength
CODE_BG_SCROLL_SECONDS = 180    # time for the code to drift up by one screenful; 0 = static

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. PAGE CONFIGURATION AND STYLING
# Typography, colours and hairline details follow the portfolio at
# https://situ0214.github.io/Portfolio/
# ============================================================

st.set_page_config(
    page_title="Brain MRI-Based Cognitive Decline Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PALETTE = {
    "paper": "#fbf9f5",       # page background (slightly lighter than before)
    "paper_alt": "#f3efe6",   # side panel
    "band": "#e6decd",        # warm tone used by the footer and the project panel
    "hero_from": "#1d3a73",   # heading bar: shades of blue
    "hero_to": "#2c55a0",
    "hero_title": "#ffffff",  # light text on the dark-blue bar
    "hero_sub": "#d6e2f8",
    "ink": "#17150f",
    "text": "#2a2720",
    "muted": "#7b7569",
    "accent": "#2d4b85",
    "panel": "#ffffff",
    "link": "#5f7fbf",
    "line": "rgba(70, 58, 34, .17)",
    "hover": "rgba(70, 58, 34, .06)",
    "glow_a": "rgba(45, 75, 133, .07)",
    "glow_b": "rgba(190, 150, 90, .10)",
    "good": "#4f8a62",
    "warn": "#b8863b",
    # Solid colours used by Matplotlib.
    "grid": "#d9d3c5",
    "series": ["#2d4b85", "#b8863b", "#5f8a6b", "#a2483b", "#7a6aa6", "#4b8c9c"],
}

# ---- Code-editor background -------------------------------------------------
# Real snippets from this project, syntax-highlighted with the VS Code "Light+"
# colours and drawn as an SVG tile that repeats behind the page.

CODE_COLUMN_LEFT = """import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNModel(nn.Module):
    \"\"\"Convolutional network for MRI slices.\"\"\"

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


def image_to_tensor(image):
    # single-channel 224 x 224 MRI slice
    image = image.convert("L")
    image = image.resize((224, 224))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)
"""

CODE_COLUMN_RIGHT = """def predict_participant(model, slices):
    with torch.no_grad():
        logits = model(slices.to(DEVICE))
        probs = torch.softmax(logits, dim=1)
        mean_probs = probs.mean(dim=0)
    label = int(torch.argmax(mean_probs))
    confidence = float(mean_probs[label])
    return label, confidence, mean_probs


# CDR = 0 -> normal,  CDR >= 0.5 -> impairment
CLASSES = {0: "Cognitively normal", 1: "Impairment"}
EPOCHS = 25


for epoch in range(1, EPOCHS + 1):
    model.train()
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
    val_acc = evaluate(model, val_loader)
    history.append({"epoch": epoch, "val_acc": val_acc})


fpr, tpr, _ = roc_curve(y_true, y_score)
auc_value = roc_auc_score(y_true, y_score)
print(f"ROC-AUC = {auc_value:.3f}")

torch.save(model.state_dict(), "best_cnn.pth")

acc = (preds == labels).float().mean().item()
precision = tp / (tp + fp)
print(f"Accuracy: {acc:.3f}")
"""

_CODE_COLORS = {
    "storage": "#0000FF", "control": "#AF00DB", "function": "#795E26", "type": "#267F99",
    "variable": "#001080", "string": "#A31515", "number": "#098658", "comment": "#008000",
    "plain": "#333333", "gutter": "#237893",
}
_CODE_STORAGE = {"def", "class", "import", "from", "as", "lambda", "self", "None", "True", "False"}
_CODE_CONTROL = {"return", "if", "else", "elif", "for", "in", "with", "try", "except", "raise",
                 "while", "pass", "not", "and", "or", "yield"}
_CODE_BUILTINS = {"print", "len", "range", "int", "float", "super", "isinstance", "str", "dict"}
_CODE_TOKEN = re.compile(
    r"(?P<comment>\#.*$)"
    r"|(?P<string>[rbfRBF]{0,2}(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'))"
    r"|(?P<number>\b\d+(?:\.\d+)?\b)"
    r"|(?P<word>[A-Za-z_]\w*)"
    r"|(?P<space>\s+)"
    r"|(?P<other>.)"
)


def _highlight_line(line):
    """Split one line of Python into (text, colour, is_comment) pieces."""
    pieces, previous = [], ""
    for match in _CODE_TOKEN.finditer(line):
        kind, text = match.lastgroup, match.group()
        if kind == "space":
            pieces.append((text, None, False))
            continue
        if kind == "word":
            following = line[match.end():].lstrip()[:1]
            if text in _CODE_STORAGE:
                colour = _CODE_COLORS["storage"]
            elif text in _CODE_CONTROL:
                colour = _CODE_COLORS["control"]
            elif previous == "def":
                colour = _CODE_COLORS["function"]
            elif previous == "class":
                colour = _CODE_COLORS["type"]
            elif text in _CODE_BUILTINS or following == "(":
                colour = _CODE_COLORS["function"]
            elif text[0].isupper():
                colour = _CODE_COLORS["type"]
            else:
                colour = _CODE_COLORS["variable"]
            previous = text
        else:
            colour = _CODE_COLORS.get(kind, _CODE_COLORS["plain"])
            previous = ""
        pieces.append((text, colour, kind == "comment"))
    return pieces


@st.cache_data(show_spinner=False)
def build_code_tile():
    """Return (base64 SVG, width, height) of a two-column, syntax-highlighted code tile."""
    line_height, font_size = 21, 13
    left = CODE_COLUMN_LEFT.rstrip("\n").split("\n")
    right = CODE_COLUMN_RIGHT.rstrip("\n").split("\n")
    rows = max(len(left), len(right))
    left += [""] * (rows - len(left))
    right += [""] * (rows - len(right))
    width, height = 1400, (rows + 2) * line_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<g font-family="Consolas,Menlo,Monaco,\'DejaVu Sans Mono\',\'Liberation Mono\',monospace" font-size="{font_size}" '
        f'fill="{_CODE_COLORS["plain"]}" style="white-space:pre" xml:space="preserve">',
    ]
    for gutter_x, code_x, lines in ((46, 62, left), (746, 762, right)):
        for number, line in enumerate(lines, start=1):
            y = (number + 1) * line_height
            parts.append(
                f'<text x="{gutter_x}" y="{y}" text-anchor="end" fill="{_CODE_COLORS["gutter"]}">{number}</text>'
            )
            if not line.strip():
                continue
            spans = []
            for text, colour, is_comment in _highlight_line(line):
                attrs = f' fill="{colour}"' if colour else ""
                attrs += ' font-style="italic"' if is_comment else ""
                spans.append(f"<tspan{attrs}>{html_escape(text, quote=False)}</tspan>")
            parts.append(f'<text x="{code_x}" y="{y}">{"".join(spans)}</text>')
    parts.append("</g></svg>")
    encoded = base64.b64encode("".join(parts).encode("utf-8")).decode()
    return encoded, width, height


def code_background_css():
    if not SHOW_CODE_BACKGROUND:
        return ""
    encoded, width, height = build_code_tile()
    animation = (
        f"animation: code-scroll {CODE_BG_SCROLL_SECONDS}s linear infinite;" if CODE_BG_SCROLL_SECONDS else ""
    )
    return f"""
    .stApp::after {{
        content: "";
        position: fixed;
        left: 0; right: 0; top: 0;
        height: calc(100vh + {height}px);
        z-index: 0;
        pointer-events: none;
        background: url("data:image/svg+xml;base64,{encoded}") 0 0 / {width}px {height}px repeat;
        opacity: {CODE_BG_OPACITY};
        will-change: transform;
        {animation}
    }}
    @keyframes code-scroll {{ to {{ transform: translateY(-{height}px); }} }}
    @media (prefers-reduced-motion: reduce) {{ .stApp::after {{ animation: none; }} }}
    """


STYLE_STATIC = """
html { scroll-behavior: smooth; }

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

/* soft background glow */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(34rem 34rem at -4rem 8rem, var(--glow-a), transparent 65%),
        radial-gradient(30rem 30rem at calc(100% + 3rem) 22rem, var(--glow-b), transparent 65%);
}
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
    max-width: none !important;
    padding: 0 var(--pad) 0 !important;
    transition: padding-left .3s ease;
}
/* when the project panel is open, the whole page moves over to make room for it */
.stApp:has(details.panel[open]) .block-container { padding-left: calc(var(--pad) + var(--panel-w)) !important; }
[data-testid="stVerticalBlock"] { gap: 0.6rem; }

/* heading bar: only as tall as its text needs */
/* the wrapper (not a spacer element) carries the breathing room below the bar */
.hero-wrap { padding-bottom: 2.4rem; }
.hero-band {
    position: relative;
    margin: 0 calc(-1 * var(--pad));
    padding: .9rem 10rem 1rem;
    background: linear-gradient(120deg, var(--hero-from), var(--hero-to));
    border-bottom: 1px solid rgba(8, 20, 48, .35);
}
.hero-band .hero-title {
    margin: 0 auto !important;
    padding: 0 !important;
    font-family: "EB Garamond", "Footlight MT", Georgia, serif !important;
    font-size: clamp(1.3rem, 2.5vw, 2.5rem) !important;
    font-weight: 700 !important;
    font-style: normal !important;
    line-height: 1.2 !important;
    letter-spacing: -.01em !important;
    color: var(--hero-title) !important;
    text-align: center !important;
    white-space: nowrap;
}
.hero-band .hero-sub {
    margin: .3rem auto 0 !important;
    padding: 0 !important;
    max-width: 60rem;
    font-size: clamp(.95rem, 1.2vw, 1.1rem) !important;
    line-height: 1.5 !important;
    color: var(--hero-sub) !important;
    text-align: center !important;
    text-wrap: balance;
}
.hero-band .hero-img {
    position: absolute;
    left: 4.6rem;
    top: 50%;
    transform: translateY(-50%);
    height: 4.6rem;
    width: auto;
    max-width: 8.5rem;
    object-fit: cover;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, .45);
    box-shadow: 0 1px 6px rgba(8, 20, 48, .35);
}
@media (max-width: 900px) {
    .hero-wrap { padding-bottom: 1.6rem; }
    .hero-band { padding: .8rem 4.2rem .9rem 4.2rem; }
    .hero-band .hero-title { white-space: normal; font-size: 1.35rem !important; }
    .hero-band .hero-img { display: none; }
    .stApp:has(details.panel[open]) .block-container { padding-left: var(--pad) !important; }
    .panel-body { width: min(var(--panel-w), 88vw); box-shadow: 6px 0 22px rgba(70, 58, 34, .25); }
}

/* GitHub logo at the right end of the heading bar */
.hero-band .hero-github {
    position: absolute;
    top: .85rem;
    right: 1.1rem;
    width: 2.6rem; height: 2.6rem;
    border-radius: 50%;
    border: 1px solid rgba(255, 255, 255, .45);
    background: rgba(255, 255, 255, .12) url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white'><path d='M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.34-3.37-1.34-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.89 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02a9.5 9.5 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.69-4.57 4.94.36.31.68.92.68 1.85v2.74c0 .27.18.58.69.48A10 10 0 0 0 12 2z'/></svg>") center / 1.45rem no-repeat;
    text-decoration: none !important;
    transition: background-color .2s ease, transform .2s ease;
}
.hero-band .hero-github:hover { background-color: rgba(255, 255, 255, .28); transform: scale(1.06); }

/* project panel: a native <details> drawer, opened by the icon in the heading bar */
.panel > summary {
    position: absolute;
    top: .85rem;
    left: 1.1rem;
    z-index: 1000002;
    width: 2.6rem; height: 2.6rem;
    border-radius: 50%;
    border: 1px solid var(--line);
    list-style: none;
    cursor: pointer;
    background: var(--panel) url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%232d4b85' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'><path d='M12 5C9.5 3.5 6 4.5 5.5 7.5C3.5 8 3 11 4.5 12.5C3.5 14.5 5 17 7 17C7.5 19 10.5 19.5 12 18Z'/><path d='M12 5C14.5 3.5 18 4.5 18.5 7.5C20.5 8 21 11 19.5 12.5C20.5 14.5 19 17 17 17C16.5 19 13.5 19.5 12 18Z'/><path d='M12 5V18'/></svg>") center / 1.55rem no-repeat;
    box-shadow: 0 1px 4px rgba(70, 58, 34, .22);
    transition: transform .2s ease, box-shadow .2s ease;
}
.panel > summary::-webkit-details-marker { display: none; }
.panel > summary::marker { content: ""; }
.panel > summary:hover { transform: scale(1.06); box-shadow: 0 2px 8px rgba(70, 58, 34, .3); }
.panel[open] > summary {
    position: fixed;
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%232d4b85' stroke-width='1.8' stroke-linecap='round'><path d='M7 7L17 17M17 7L7 17'/></svg>");
    background-size: 1.05rem;
}
.panel-body {
    position: fixed;
    top: 0; left: 0; bottom: 0;
    z-index: 1000001;
    width: var(--panel-w);
    padding: 4.4rem 1.25rem 1.5rem;
    overflow-y: auto;
    background: var(--band);
    border-right: 1px solid var(--line);
    box-shadow: 2px 0 10px rgba(70, 58, 34, .12);
    text-align: left;
    animation: panel-in .3s ease;
}
@keyframes panel-in { from { transform: translateX(-100%); } to { transform: none; } }
.hero-band .panel-body a { color: var(--accent) !important; }
.panel-chart { display: block; width: 100%; height: auto; margin-top: .4rem; }

/* side panel */
[data-testid="stSidebar"] {
    background: var(--band);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
[data-testid="stSidebar"] hr { margin: 1.1rem 0; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted); }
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
.side-list { margin: 0 0 1.1rem; padding: 0; list-style: none; border-bottom: 1px solid var(--line); }
.side-list li { padding: .65rem 0; border-top: 1px solid var(--line); font-size: 1.05rem; line-height: 1.4; }
.side-list a, [data-testid="stSidebar"] a { color: var(--accent) !important; }
.side-text { margin: 0 0 .8rem; font-size: .92rem; line-height: 1.6; color: var(--muted); text-align: justify; hyphens: auto; }

/* links */
a, [data-testid="stMarkdownContainer"] a {
    color: var(--link) !important;
    text-decoration: underline;
    text-decoration-color: rgba(95, 127, 191, .55);
    text-decoration-thickness: 1px;
    text-underline-offset: .22em;
    transition: color .2s ease, text-decoration-color .2s ease;
}
a:hover, [data-testid="stMarkdownContainer"] a:hover { color: var(--accent) !important; text-decoration-color: currentColor; }

/* rules */
[data-testid="stMarkdownContainer"] hr { border: 0; border-top: 1px solid var(--line); margin: 1.25rem 0; }
.divider-line { height: 1px; margin: 1.5rem 0; border: 0; background: var(--line); }

/* headings: one consistent scale */
.section-head { margin: 0 0 1rem; }
.section-head h2 {
    margin: 0 !important;
    padding: 0 !important;
    font-family: var(--name-font) !important;
    font-size: clamp(1.55rem, 2.4vw, 1.95rem) !important;
    font-weight: 400 !important;
    line-height: 1.1 !important;
    letter-spacing: -.015em;
    color: var(--ink);
}
.section-head.compact h2 {
    font-family: "EB Garamond", "Footlight MT", Georgia, serif !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
}
.section-head::after { content: ""; display: block; width: 3rem; height: 2px; margin-top: .9rem; background: var(--accent); }
.group-title { margin: 1.4rem 0 .8rem; padding: 0 !important; font-size: 1.4rem !important; font-weight: 400 !important; line-height: 1.2 !important; letter-spacing: -.005em; color: var(--ink); }
.sub-title { margin: 0 0 .5rem; font-size: 1.1rem; font-weight: 400; line-height: 1.35; color: var(--ink); }
.col-head { min-height: 3.1rem; font-size: 1rem; line-height: 1.3; }
.row-label { margin: 1.25rem 0 .6rem; font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }

/* body text */
.lead { max-width: 52rem; margin: 0 0 1rem; font-size: 1.05rem; line-height: 1.75; letter-spacing: .01em; text-align: justify; hyphens: auto; color: var(--text); }
.section-intro { max-width: 52rem; margin: 0 0 1.5rem; font-size: 1.08rem; line-height: 1.8; letter-spacing: .015em; text-align: justify; hyphens: auto; color: var(--text); }
.lead code, .section-intro code {
    font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace !important;
    font-size: .82em; padding: .05rem .35rem; border: 1px solid var(--line); border-radius: 3px;
    background: var(--hover); color: var(--ink);
}
.field-label { margin: .6rem 0 .35rem; font-size: .72rem; letter-spacing: .13em; text-transform: uppercase; color: var(--muted); }
.caption { margin: .6rem 0 0; max-width: 52rem; font-size: .92rem; line-height: 1.6; color: var(--muted); }

/* explanation panel (right) */
.aside { padding-left: 1.5rem; border-left: 1px solid var(--line); }
.aside p { margin: 0 0 1rem; font-size: 1rem; line-height: 1.75; letter-spacing: .01em; text-align: justify; hyphens: auto; }
.aside b { font-weight: 600; color: var(--ink); }

/* prediction box: the main element of the dashboard */
.st-key-predict_box {
    padding: 1.4rem 1.6rem 1.5rem;
    background: var(--panel);
    border: 1px solid var(--line);
    border-bottom: 4px solid var(--accent);
    border-radius: 10px;
    box-shadow: 0 8px 28px rgba(40, 52, 90, .10);
}
.st-key-predict_box [data-testid="stFileUploaderDropzone"] { background: var(--paper); }

/* plain-language prediction result */
.verdict { display: flex; align-items: center; gap: .75rem; max-width: 25rem; padding: .65rem .9rem; border: 1px solid var(--line); border-left: 4px solid var(--good); border-radius: 8px; background: var(--paper); }
.verdict.positive { border-left-color: var(--warn); }
.verdict-icon { flex: none; display: grid; place-items: center; width: 2.1rem; height: 2.1rem; border-radius: 50%; background: var(--good); color: #fff; font-size: 1.15rem; font-weight: 700; line-height: 1; }
.verdict.positive .verdict-icon { background: var(--warn); }
.verdict-title { font-family: var(--name-font) !important; font-size: 1.3rem; line-height: 1.15; color: var(--ink); }
.verdict-sub { margin-top: .1rem; font-size: .88rem; line-height: 1.4; color: var(--muted); }
.conf { max-width: 25rem; margin-top: .9rem; }
.conf-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; font-size: 1rem; color: var(--text); }
.conf-head b { font-weight: 600; color: var(--ink); }
.probbar { display: flex; height: .75rem; margin-top: .45rem; overflow: hidden; border-radius: 999px; background: var(--line); }
.pb-n { background: var(--good); }
.pb-i { background: var(--warn); }
.legend { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .2rem 1rem; margin-top: .5rem; font-size: .92rem; color: var(--text); }
.dot { display: inline-block; width: .6rem; height: .6rem; margin-right: .4rem; border-radius: 50%; }
.dot.n { background: var(--good); }
.dot.i { background: var(--warn); }

/* about the experiment: compact cards */
.exp-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .9rem; }
.exp-card { padding: .75rem 1rem .85rem; border-left: 2px solid var(--accent); background: linear-gradient(90deg, var(--hover), transparent 90%), var(--paper); }
.exp-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: .1rem 1rem; }
.entry-label { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.entry-date { font-size: 1.02rem; color: var(--ink); }
.exp-card p { margin: .3rem 0 0; font-size: .98rem; line-height: 1.6; color: var(--text); }
.exp-note { margin: .8rem 0 0; font-size: .93rem; line-height: 1.6; color: var(--muted); }
@media (max-width: 700px) { .exp-grid { grid-template-columns: 1fr; } }

/* phones: training = one experiment per line (its accuracy and loss curves side by side);
   validation = two plots per line (2 x 2) */
@media (max-width: 640px) {
    .st-key-training_row [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 1rem !important; }
    .st-key-training_row [data-testid="stColumn"], .st-key-training_row [data-testid="column"] {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }
    .st-key-validation_row [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: .5rem !important; }
    .st-key-validation_row [data-testid="stColumn"], .st-key-validation_row [data-testid="column"] {
        flex: 0 0 calc(50% - .25rem) !important;
        width: calc(50% - .25rem) !important;
        min-width: calc(50% - .25rem) !important;
    }
    .st-key-predict_box { padding: 1rem 1rem 1.1rem; }
}

/* inputs */
[data-baseweb="tab-list"] { gap: 1.5rem; background: transparent; }
button[data-baseweb="tab"] { background: transparent; padding: .45rem 0; height: auto; }
button[data-baseweb="tab"] p { font-size: 1rem; color: var(--muted); }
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

.stButton > button {
    padding: .4rem 1.1rem;
    border: 1px solid var(--ink) !important;
    border-radius: 999px;
    background: linear-gradient(var(--ink), var(--ink)) no-repeat left center / 0% 100% !important;
    color: var(--ink);
    transition: background-size .4s cubic-bezier(.2, .7, .2, 1), color .4s ease;
}
.stButton > button p { color: inherit !important; font-size: .95rem; }
.stButton > button:hover, .stButton > button:focus-visible {
    background-size: 100% 100% !important;
    color: var(--paper) !important;
    outline: none;
}

[data-testid="stAlert"] { background: var(--panel); border: 1px solid var(--line); border-radius: 4px; }
[data-testid="stAlert"] * { color: var(--text) !important; }
[data-testid="stSpinner"] * { color: var(--muted) !important; }

/* plots get a soft paper backing so the code behind them never disturbs the curves */
[data-testid="stImage"] img, [data-testid="stImageContainer"] img { background: rgba(251, 249, 245, .94); border-radius: 6px; }

/* tables rendered from CSV files */
.table-wrap { overflow: auto; background: var(--paper); margin: .25rem 0 1rem; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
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

/* footer */
.site-footer {
    margin: 1.75rem calc(-1 * var(--pad)) 0;
    padding: 1.4rem 1.5rem 1.5rem;
    background: var(--band);
    border-top: 1px solid var(--line);
    text-align: center !important;
}
.site-footer p { text-align: center !important; }
.site-footer .disclaimer { max-width: 52rem; margin: 0 auto; font-size: .88rem; line-height: 1.65; color: #4d473b; }
.site-footer .copyright { margin: .9rem 0 0; font-size: .92rem; letter-spacing: .02em; color: var(--accent) !important; }

@media (max-width: 900px) {
    .aside { padding-left: 0; border-left: 0; }
}
"""


def build_style(p):
    root = f"""
    :root {{
        --paper: {p['paper']}; --paper-alt: {p['paper_alt']}; --band: {p['band']};
        --hero-from: {p['hero_from']}; --hero-to: {p['hero_to']};
        --hero-title: {p['hero_title']}; --hero-sub: {p['hero_sub']};
        --panel-w: 20rem;
        --ink: {p['ink']}; --text: {p['text']}; --muted: {p['muted']}; --accent: {p['accent']};
        --panel: {p['panel']}; --link: {p['link']}; --line: {p['line']}; --hover: {p['hover']};
        --glow-a: {p['glow_a']}; --glow-b: {p['glow_b']};
        --good: {p['good']}; --warn: {p['warn']};
        --pad: max(1.5rem, calc((100vw - 80rem) / 2));
        color-scheme: light;
        --name-font: "Footlight MT Light", "Footlight MT", "EB Garamond", Georgia, serif;
        --body: Perpetua, "EB Garamond", "Palatino Linotype", "Book Antiqua", Georgia, serif;
    }}
    """
    font_import = (
        "@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:"
        "ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');"
    )
    return f"<style>{font_import}{root}{STYLE_STATIC}{code_background_css()}</style>"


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


def table_html(df, max_height="16rem"):
    table = df.to_html(
        index=False,
        classes="data-table",
        border=0,
        na_rep="–",
        float_format=lambda v: f"{v:.4f}",
    )
    table = "".join(line.strip() for line in table.splitlines())
    return f'<div class="table-wrap" style="max-height:{max_height}">{table}</div>'


def render_table(df, max_height="16rem"):
    st.markdown(table_html(df, max_height), unsafe_allow_html=True)


def find_hero_image():
    """Look for the heading picture next to app.py (also in an 'images' or 'assets' sub-folder)."""
    folders = [APP_DIR, APP_DIR / "images", APP_DIR / "assets", Path.cwd()]
    stem = Path(HERO_IMAGE_NAME).stem
    for folder in folders:
        exact = folder / HERO_IMAGE_NAME
        if exact.exists():
            return exact
        for pattern in (f"{stem}.*", "Screenshot*164732*.*", "brain_mri.*", "brain-mri.*", "hero.*"):
            for match in sorted(folder.glob(pattern)):
                if match.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    return match
    return None


@st.cache_data(show_spinner=False)
def encode_image(path_string, modified_time):
    image = Image.open(path_string).convert("RGB")
    image.thumbnail((420, 420))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


def hero_image_html():
    path = find_hero_image()
    if path is None:
        return ""
    try:
        encoded = encode_image(str(path), path.stat().st_mtime)
    except Exception:
        return ""
    return f'<img class="hero-img" alt="Brain MRI" src="data:image/png;base64,{encoded}">'


def keyed_container(key, border_fallback=False):
    """A container with a CSS hook (st-key-<key>); falls back gracefully on older Streamlit."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container(border=border_fallback)


def section_head(title):
    html(f'<div class="section-head"><h2>{title}</h2></div>')


# ============================================================
# 4. MODEL ARCHITECTURE
# The checkpoint may come from either of two layouts:
#   (a) named layers: conv1 / conv2 / conv3 / fc1 / fc2
#   (b) nn.Sequential blocks: features.N / classifier.N
# Layout (b) is rebuilt automatically from the tensor shapes stored in the
# checkpoint, so the architecture always matches the saved weights.
# ============================================================

class CNNModel(nn.Module):
    """Layout (a): named layers."""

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


def infer_sequential_layout(shapes):
    """Read layer sizes for layout (b) from a {key: shape} mapping."""
    conv_ids = sorted(
        {int(k.split(".")[1]) for k, s in shapes.items()
         if k.startswith("features.") and k.endswith(".weight") and len(s) == 4}
    )
    fc_ids = sorted(
        {int(k.split(".")[1]) for k, s in shapes.items()
         if k.startswith("classifier.") and k.endswith(".weight") and len(s) == 2}
    )
    if not conv_ids or not fc_ids:
        raise ValueError("The checkpoint has no convolutional or fully connected layers that can be recognised.")

    convs = [tuple(shapes[f"features.{i}.weight"]) for i in conv_ids]   # (out, in, kh, kw)
    fcs = [tuple(shapes[f"classifier.{i}.weight"]) for i in fc_ids]     # (out, in)

    last_channels = convs[-1][0]
    flat_size = fcs[0][1]
    side = int(round((flat_size / last_channels) ** 0.5))
    if flat_size % last_channels or side * side * last_channels != flat_size:
        raise ValueError(
            f"The first fully connected layer expects {flat_size} inputs, which does not "
            f"correspond to a square feature map with {last_channels} channels."
        )
    return conv_ids, fc_ids, convs, fcs, side


class SequentialCNN(nn.Module):
    """Layout (b): a Conv-ReLU-MaxPool feature extractor followed by a classifier."""

    def __init__(self, convs, fcs, side, input_size=224):
        super().__init__()
        layers = []
        self.conv_positions = []
        size = input_size
        for n, (out_c, in_c, kh, _kw) in enumerate(convs):
            self.conv_positions.append(len(layers))
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=kh, padding=kh // 2))
            layers.append(nn.ReLU())
            if n < len(convs) - 1:
                layers.append(nn.MaxPool2d(2))
                size //= 2
        # Bring the final feature map to the size the classifier was trained on.
        if size // 2 >= side:
            layers.append(nn.MaxPool2d(2))
            size //= 2
        if size != side:
            layers.append(nn.AdaptiveAvgPool2d((side, side)))
        self.features = nn.Sequential(*layers)

        head = [nn.Flatten()]
        self.fc_positions = []
        for n, (out_f, in_f) in enumerate(fcs):
            self.fc_positions.append(len(head))
            head.append(nn.Linear(in_f, out_f))
            if n < len(fcs) - 1:
                head.append(nn.ReLU())
                head.append(nn.Dropout(0.4))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def remap_sequential_state(model, state, conv_ids, fc_ids):
    """Rename checkpoint keys to this model's module positions, refusing to drop any weights."""
    remapped, used = {}, set()
    for block, positions, ids in (
        ("features", model.conv_positions, conv_ids),
        ("classifier", model.fc_positions, fc_ids),
    ):
        for position, old_id in zip(positions, ids):
            for kind in ("weight", "bias"):
                old_key = f"{block}.{old_id}.{kind}"
                remapped[f"{block}.{position}.{kind}"] = state[old_key]
                used.add(old_key)
    leftover = [k for k in state if k not in used]
    if leftover:
        raise ValueError(f"The checkpoint contains layers this app cannot rebuild: {leftover}")
    return remapped


@st.cache_resource(show_spinner="Loading the trained CNN model...")
def load_model(model_path_string):
    model_path = Path(model_path_string)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}. "
            "Place Best_performing_CNN_model.pth in the same folder as app.py."
        )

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

    if "conv1.weight" in cleaned_state:
        model = CNNModel().to(DEVICE)
        model.load_state_dict(cleaned_state, strict=True)
    elif "features.0.weight" in cleaned_state and any(k.startswith("classifier.") for k in cleaned_state):
        shapes = {k: tuple(v.shape) for k, v in cleaned_state.items()}
        conv_ids, fc_ids, convs, fcs, side = infer_sequential_layout(shapes)
        model = SequentialCNN(convs, fcs, side).to(DEVICE)
        model.load_state_dict(
            remap_sequential_state(model, cleaned_state, conv_ids, fc_ids), strict=True
        )
    else:
        raise ValueError(
            "The checkpoint layout is not recognised. Layer names found: "
            + ", ".join(list(cleaned_state)[:8])
        )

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


def load_image_upload(uploaded_file):
    """One JPG/JPEG slice -> tensor of shape [1, 1, 224, 224]."""
    image = Image.open(uploaded_file)
    return image_to_tensor(image).unsqueeze(0)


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
    """Average the class probabilities over all supplied slices (1 for an image, 10 for a tensor)."""
    if slice_tensor.ndim != 4 or slice_tensor.shape[0] < 1 or tuple(slice_tensor.shape[1:]) != (1, 224, 224):
        raise ValueError(f"Unexpected input shape: {tuple(slice_tensor.shape)}")

    slice_tensor = slice_tensor.to(DEVICE)
    with torch.no_grad():
        logits = model(slice_tensor)
        probabilities = torch.softmax(logits, dim=1)
        participant_probabilities = probabilities.mean(dim=0)

    predicted_class = int(torch.argmax(participant_probabilities).item())
    confidence = float(participant_probabilities[predicted_class].item())
    return predicted_class, confidence, participant_probabilities.cpu().numpy(), int(slice_tensor.shape[0])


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

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))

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

    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)

    fig.tight_layout()
    show_fig(fig)


@st.cache_data(show_spinner=False)
def metric_panel_content(df1, df2):
    """HTML for the overall metric comparison shown in the project panel."""
    if df1 is None and df2 is None:
        return '<p class="side-text">The metrics CSV files were not found.</p>'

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
        parts = ['<p class="side-text">The metrics files do not have recognisable metric columns. Their contents are shown below.</p>']
        for label, frame in (("Experiment 1", df1), ("Experiment 2", df2)):
            if frame is not None:
                parts.append(f'<p class="sub-title">{label}</p>' + table_html(frame, "10rem"))
        return "".join(parts)

    plot_df = pd.DataFrame(records)
    pivot = plot_df.pivot_table(index="Metric", columns="Experiment", values="Value", aggfunc="first")
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    pivot.plot(kind="bar", ax=ax, width=0.74)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, max(1.0, float(plot_df["Value"].max()) * 1.12))
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(title="", loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", transparent=True)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img class="panel-chart" alt="Overall performance metric comparison" src="data:image/png;base64,{encoded}">'


def plot_validation_results(df, title):
    """Draw one validation plot: a ROC curve when labels and probabilities exist, otherwise a score bar chart."""
    if df is None or df.empty:
        st.info(f"{title}: CSV file not found or empty.")
        return

    drawn = False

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
                fig, ax = plt.subplots(figsize=(3.0, 3.0))
                ax.plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {auc_value:.3f}")
                ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=PALETTE["grid"])
                ax.set_title("ROC curve")
                ax.set_xlabel("False positive rate", fontsize=8)
                ax.set_ylabel("True positive rate", fontsize=8)
                ax.legend(loc="lower right", fontsize=7.5)
                ax.grid(alpha=0.4)
                fig.tight_layout()
                show_fig(fig)
                drawn = True
        except Exception as exc:
            st.caption(f"ROC curve was not generated: {exc}")

    # Otherwise, plot a score column against a category column when the file has them.
    if not drawn:
        value_col = find_column(df, ["value", "score", "accuracy", "precision", "recall", "f1", "auc"])
        category_col = find_column(df, ["metric", "dataset", "split", "experiment", "class", "label"])
        if value_col and category_col and value_col != category_col:
            temp = df[[category_col, value_col]].copy()
            temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
            temp = temp.dropna()
            if 0 < len(temp) <= 30:
                fig, ax = plt.subplots(figsize=(3.0, 3.0))
                ax.bar(temp[category_col].astype(str), temp[value_col])
                ax.set_title(title)
                ax.set_ylabel(str(value_col), fontsize=8)
                ax.tick_params(axis="x", rotation=30)
                ax.grid(axis="y", alpha=0.4)
                ax.set_axisbelow(True)
                fig.tight_layout()
                show_fig(fig)
                drawn = True

    if not drawn:
        st.info(f"{title}: no ROC curve or summary plot could be drawn from this file.")


# ============================================================
# 7. HEADING BAR WITH PROJECT PANEL
# The icon at the left of the heading opens a drawer holding the links and the
# overall metric comparison. It is plain HTML (<details>), so it does not depend
# on Streamlit's own sidebar button.
# ============================================================

metrics1 = load_csv(CSV_FILES["Metrics – Experiment 1"])
metrics2 = load_csv(CSV_FILES["Metrics – Experiment 2"])

html(
    f"""
    <div class="hero-wrap">
    <div class="hero-band">
        <details class="panel">
            <summary title="Project panel" aria-label="Open or close the project panel"></summary>
            <div class="panel-body">
                <p class="side-brand">Project Panel</p>
                <hr class="divider-line" style="margin:.8rem 0 1rem">
                <p class="side-h">Project repository</p>
                <ul class="side-list">
                    <li><a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">GitHub repository ↗</a></li>
                </ul>
                <p class="side-h">Datasets</p>
                <ul class="side-list">
                    <li><a href="{OASIS1_URL}" target="_blank" rel="noopener noreferrer">OASIS-1 ↗</a></li>
                    <li><a href="{OASIS2_URL}" target="_blank" rel="noopener noreferrer">OASIS-2 ↗</a></li>
                </ul>
                <hr class="divider-line" style="margin:1rem 0">
                <p class="side-h">Overall performance metric comparison</p>
                <p class="side-text">Grouped bars compare accuracy, precision, recall, F1-score and ROC-AUC
                (score on the vertical axis) between Experiment 1 and Experiment 2.</p>
                {metric_panel_content(metrics1, metrics2)}
            </div>
        </details>
        <a class="hero-github" href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer" title="Project repository on GitHub" aria-label="Project repository on GitHub"></a>
        {hero_image_html()}
        <h1 class="hero-title">Brain MRI-Based Cognitive Decline Prediction System</h1>
        <p class="hero-sub">A CNN-based academic project exploring cognitive impairment classification and cross-dataset generalization.</p>
    </div>
    </div>
    """
)


# ============================================================
# 9. MRI INPUT AND PREDICTION (main focus, left) AND EXPLANATION (right)
# ============================================================

main_col, aside_col = st.columns([1.9, 1], gap="large")

with aside_col:
    html(
        """
        <div class="aside">
            <div class="section-head compact"><h2>Understanding cognitive decline</h2></div>
            <p>Cognitive decline refers to a reduction in abilities such as memory, thinking, reasoning and everyday
            cognitive functioning. In this project, cognitive status is represented using the Clinical Dementia Rating
            (CDR): <b>CDR = 0</b> is treated as the cognitively normal category, while <b>CDR ≥ 0.5</b> is treated as
            the CDR-positive cognitive impairment category.</p>
            <p>This dashboard uses a trained Convolutional Neural Network (CNN) to analyse structural brain MRI slices
            and estimate the participant-level category. It also presents the statistical results of two reciprocal
            experiments conducted on OASIS-1 and OASIS-2.</p>
        </div>
        """
    )

uploaded_image = None
uploaded_pt = None
prediction = None

with main_col, keyed_container("predict_box", border_fallback=True):
    section_head("MRI input and prediction")
    html(
        """
        <p class="lead">Upload a single JPG/JPEG MRI slice, or one <code>.pt</code> tensor containing the 10 slices of
        one participant, with shape <code>[10, 1, 224, 224]</code>. Please do not upload slices from different
        participants or the complete dataset tensor.</p>
        <p class="field-label">Select input format</p>
        """
    )

    tab_image, tab_tensor = st.tabs(["Upload one JPG/JPEG image", "Upload one preprocessed .pt tensor"])

    with tab_image:
        uploaded_image = st.file_uploader(
            "Select one MRI slice image",
            type=["jpg", "jpeg"],
            accept_multiple_files=False,
            help="Choose a single MRI slice in JPG/JPEG format.",
        )
        if uploaded_image is not None:
            st.caption(f"Selected file: {uploaded_image.name}")
            st.image(Image.open(uploaded_image), caption="Uploaded slice", width=240)
            uploaded_image.seek(0)
        run_image = call_stretch(st.button, "Run prediction", key="run_image")

    with tab_tensor:
        uploaded_pt = st.file_uploader(
            "Upload one participant-level .pt tensor",
            type=["pt"],
            accept_multiple_files=False,
            help="Expected shape: [10, 1, 224, 224].",
        )
        if uploaded_pt is not None:
            st.caption(f"Selected file: {uploaded_pt.name}")
        run_tensor = call_stretch(st.button, "Run prediction", key="run_tensor")

    if run_image or run_tensor:
        try:
            slice_tensor = None
            if run_image:
                if uploaded_image is None:
                    st.error("Please upload a JPG/JPEG image before running prediction.")
                else:
                    slice_tensor = load_image_upload(uploaded_image)
            else:
                if uploaded_pt is None:
                    st.error("Please upload a .pt tensor before running prediction.")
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

    if prediction is not None:
        predicted_class, confidence, probabilities, n_slices = prediction

        normal_pct = float(probabilities[0]) * 100
        impaired_pct = float(probabilities[1]) * 100
        confidence_pct = confidence * 100
        level = "High" if confidence_pct >= 80 else "Moderate" if confidence_pct >= 65 else "Low"

        if predicted_class == 0:
            verdict_class, icon = "normal", "✓"
            title = "Cognitively normal"
            sub = "The model places this scan in the CDR = 0 category."
        else:
            verdict_class, icon = "positive", "!"
            title = "Cognitive impairment likely"
            sub = "The model places this scan in the CDR ≥ 0.5 category."

        if n_slices == 1:
            basis = "Based on 1 MRI slice. A single slice is less reliable than the full set of 10."
        else:
            basis = f"Based on {n_slices} MRI slices; the model averages its estimate across all of them."

        html('<h3 class="group-title">Prediction result</h3>')
        html(
            f"""
            <div class="verdict {verdict_class}">
                <div class="verdict-icon">{icon}</div>
                <div>
                    <div class="verdict-title">{title}</div>
                    <div class="verdict-sub">{sub}</div>
                </div>
            </div>
            <div class="conf">
                <div class="conf-head"><span>Model confidence</span><b>{confidence_pct:.1f}% · {level}</b></div>
                <div class="probbar">
                    <span class="pb-n" style="width:{normal_pct:.2f}%"></span>
                    <span class="pb-i" style="width:{impaired_pct:.2f}%"></span>
                </div>
                <div class="legend">
                    <span><i class="dot n"></i>Normal (CDR = 0) · {normal_pct:.1f}%</span>
                    <span><i class="dot i"></i>Impairment (CDR ≥ 0.5) · {impaired_pct:.1f}%</span>
                </div>
            </div>
            <p class="caption">{basis}</p>
            """
        )

html('<hr class="divider-line">')


# ============================================================
# 10. EXPERIMENTAL RESULTS AND STATISTICAL CURVES
# ============================================================

section_head("Experimental results and statistical curves")
html(
    """
    <p class="section-intro">Training curves show accuracy and loss against epoch for the training and validation sets.
    Validation results are shown as receiver operating characteristic (ROC) curves, plotted as true positive rate against
    false positive rate and summarised by the ROC-AUC, for internal validation and for cross-dataset evaluation, where
    participant-level predictions are available.</p>
    """
)

history1 = load_csv(CSV_FILES["Training history – Experiment 1"])
history2 = load_csv(CSV_FILES["Training history – Experiment 2"])
internal1 = load_csv(CSV_FILES["Internal validation – Experiment 1"])
internal2 = load_csv(CSV_FILES["Internal validation – Experiment 2"])
cross1 = load_csv(CSV_FILES["Cross-dataset validation – Experiment 1"])
cross2 = load_csv(CSV_FILES["Cross-dataset validation – Experiment 2"])

# --- Training and validation curves: Experiment 1 and Experiment 2 in one row ---
html('<h3 class="group-title" style="margin-top:0">Training and validation curves</h3>')
with keyed_container("training_row"):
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

html('<hr class="divider-line" style="margin:1.75rem 0">')

# --- Internal and cross-dataset validation: all four plots in one row (2 x 2 on phones) ---
html('<h3 class="group-title" style="margin-top:0">Internal and cross-dataset validation results</h3>')

validation_panels = [
    ("Experiment 1", "Internal validation", internal1, "Experiment 1 internal validation"),
    ("Experiment 1", "Cross-dataset validation · OASIS-1 → OASIS-2", cross1, "OASIS-1 to OASIS-2"),
    ("Experiment 2", "Internal validation", internal2, "Experiment 2 internal validation"),
    ("Experiment 2", "Cross-dataset validation · OASIS-2 → OASIS-1", cross2, "OASIS-2 to OASIS-1"),
]
with keyed_container("validation_row"):
    for column, (experiment, heading, frame, plot_title) in zip(st.columns(4, gap="medium"), validation_panels):
        with column:
            html(
                f'<p class="row-label" style="margin:0 0 .25rem">{experiment}</p>'
                f'<p class="sub-title col-head">{heading}</p>'
            )
            plot_validation_results(frame, plot_title)

html('<hr class="divider-line">')


# ============================================================
# 11. ABOUT THE EXPERIMENT
# ============================================================

section_head("About the experiment")

html(
    """
    <p class="section-intro" style="margin-bottom:.9rem">Two reciprocal experiments tested whether a CNN trained on one
    OASIS dataset can generalise to the other.</p>
    <div class="exp-grid">
        <div class="exp-card">
            <div class="exp-top"><span class="entry-label">Experiment 1</span><span class="entry-date">OASIS-1 → OASIS-2</span></div>
            <p>The CNN was trained on OASIS-1 participants and assessed through participant-level internal validation. It was
            then evaluated on OASIS-2, which was not used during training.</p>
        </div>
        <div class="exp-card">
            <div class="exp-top"><span class="entry-label">Experiment 2</span><span class="entry-date">OASIS-2 → OASIS-1</span></div>
            <p>A separately trained CNN was developed on OASIS-2 and evaluated on OASIS-1. This reverse direction offers a
            second view of cross-dataset generalization.</p>
        </div>
    </div>
    <p class="exp-note">For participant-level inference, the model averages the predicted class probabilities of 10 selected MRI
    slices into a single prediction. The experiments compare accuracy, precision, recall, F1-score and ROC-AUC, where these
    metrics are available in the supplied result files.</p>
    """
)


# ============================================================
# 12. FOOTER
# ============================================================

html(
    f"""
    <div class="site-footer">
        <p class="disclaimer">This application is intended for academic demonstration only and is not a
        substitute for professional medical assessment or clinical diagnosis.</p>
        <p class="copyright">© {datetime.now().year} {OWNER_NAME}. All rights reserved.</p>
    </div>
    """
)
