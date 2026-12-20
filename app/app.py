from pathlib import Path
import io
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
from torchvision import transforms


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
# ============================================================

st.set_page_config(
    page_title="Brain MRI-Based Cognitive Decline Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --blue: #2563A6;
        --blue-dark: #173F6B;
        --blue-light: #DCEBFA;
        --page: #F5F8FC;
        --surface: #FFFFFF;
        --text: #1E293B;
        --muted: #64748B;
        --border: #8BB7E5;
    }

    .stApp {
        background: var(--page);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #EDF4FB;
        border-right: 2px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .top-band {
        background: linear-gradient(105deg, #173F6B 0%, #2563A6 58%, #4C87C5 100%);
        color: white;
        padding: 30px 34px 26px 34px;
        border-radius: 13px;
        margin: 0 0 24px 0;
        border: 1px solid #174B80;
        box-shadow: 0 4px 14px rgba(23, 63, 107, 0.12);
    }

    .top-band h1 {
        color: white !important;
        font-size: 2rem !important;
        line-height: 1.25 !important;
        margin: 0 0 8px 0 !important;
        font-weight: 700 !important;
    }

    .top-band p {
        color: #EAF3FC !important;
        margin: 0 !important;
        font-size: 0.98rem;
    }

    .section-card {
        background: var(--surface);
        border: 1.5px solid var(--border);
        border-radius: 12px;
        padding: 20px 22px;
        margin: 0 0 18px 0;
        box-shadow: 0 2px 8px rgba(37, 99, 166, 0.045);
    }

    .section-card h3 {
        color: var(--blue-dark);
        margin-top: 0;
    }

    .small-muted {
        color: var(--muted);
        font-size: 0.88rem;
    }

    .result-normal {
        background: #EAF6EF;
        border: 1.5px solid #77B994;
        border-radius: 10px;
        padding: 17px;
    }

    .result-positive {
        background: #FFF4E8;
        border: 1.5px solid #E5A45B;
        border-radius: 10px;
        padding: 17px;
    }

    div[data-testid="stMetric"] {
        background: #F8FBFF;
        border: 1px solid #C6DDF3;
        padding: 12px;
        border-radius: 9px;
    }

    .stButton button, .stDownloadButton button {
        border-radius: 8px;
        border: 1px solid var(--blue);
    }

    a {
        color: #1D5F9E !important;
    }

    hr {
        border-color: #D6E4F2;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. MODEL ARCHITECTURE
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
# 4. DATA AND INPUT PREPROCESSING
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
# 5. CSV-DRIVEN EXPERIMENT FIGURES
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
        st.dataframe(df, use_container_width=True)
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    plotted = False

    for col in acc_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        axes[0].plot(epoch_values, values, marker="o", linewidth=2, label=str(col))
        plotted = True

    axes[0].set_title("Training / validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.25)
    if acc_cols:
        axes[0].legend(fontsize=8)

    for col in loss_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        axes[1].plot(epoch_values, values, marker="o", linewidth=2, label=str(col))
        plotted = True

    axes[1].set_title("Training / validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    if loss_cols:
        axes[1].legend(fontsize=8)

    fig.suptitle(experiment_name, fontsize=12, fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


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
            st.write("Experiment 1")
            st.dataframe(df1, use_container_width=True)
        if df2 is not None:
            st.write("Experiment 2")
            st.dataframe(df2, use_container_width=True)
        return

    plot_df = pd.DataFrame(records)
    pivot = plot_df.pivot_table(index="Metric", columns="Experiment", values="Value", aggfunc="first")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pivot.plot(kind="bar", ax=ax, width=0.72)
    ax.set_title("Metric comparison across reciprocal experiments")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, max(1.0, float(plot_df["Value"].max()) * 1.12))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="")
    plt.xticks(rotation=0)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def plot_validation_results(df, title):
    if df is None or df.empty:
        st.info(f"{title}: CSV file not found or empty.")
        return

    # Prefer a compact table when the CSV already contains participant-level rows.
    st.dataframe(df, use_container_width=True, hide_index=True)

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
                fig, ax = plt.subplots(figsize=(5.8, 4.2))
                ax.plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {auc_value:.3f}")
                ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
                ax.set_title(f"{title} — ROC curve")
                ax.set_xlabel("False positive rate")
                ax.set_ylabel("True positive rate")
                ax.legend(loc="lower right")
                ax.grid(alpha=0.22)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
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
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.bar(temp[category_col].astype(str), temp[value_col])
            ax.set_title(title)
            ax.set_ylabel(str(value_col))
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ============================================================
# 6. LEFT SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 🧠 Project Panel")
    st.markdown("---")

    st.markdown("### Project repository")
    st.markdown(f"[Open GitHub project ↗]({GITHUB_URL})")
    if "YOUR_USERNAME" in GITHUB_URL or "YOUR_REPOSITORY" in GITHUB_URL:
        st.caption("Edit GITHUB_URL in app.py and add your actual repository address.")

    st.markdown("### Datasets")
    st.markdown(f"[OASIS-1 dataset website ↗]({OASIS1_URL})")
    st.markdown(f"[OASIS-2 dataset website ↗]({OASIS2_URL})")

    st.markdown("---")
    st.markdown("### Study overview")
    st.markdown(
        """
        - **Input:** 10 selected MRI slices
        - **Model:** Convolutional Neural Network
        - **Output:** Participant-level CDR category
        - **Experiments:** Reciprocal OASIS-1 / OASIS-2 evaluation
        """
    )
    st.markdown("---")
    st.caption("Academic project · MRI-based classification")


# ============================================================
# 7. MAIN DASHBOARD HEADER AND INTRODUCTION
# ============================================================

st.markdown(
    """
    <div class="top-band">
        <h1>Brain MRI-Based Cognitive Decline Prediction System</h1>
        <p>A CNN-based academic project exploring cognitive impairment classification and cross-dataset generalization.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Understanding cognitive decline")
st.markdown(
    """
    Cognitive decline refers to a reduction in abilities such as memory, thinking,
    reasoning, and everyday cognitive functioning. In this project, cognitive status
    is represented using the Clinical Dementia Rating (CDR): **CDR = 0** is treated
    as the cognitively normal category, while **CDR ≥ 0.5** is treated as the
    CDR-positive cognitive impairment category.

    This dashboard uses a trained Convolutional Neural Network (CNN) to analyse
    structural brain MRI slices and estimate the participant-level category. It also
    presents the statistical results of two reciprocal experiments using OASIS-1
    and OASIS-2.
    """
)

st.info(
    "Important: this is an academic model demonstration. A CDR-positive prediction "
    "is not a diagnosis of Alzheimer's disease or any other medical condition."
)


# ============================================================
# 8. MRI INPUT AND PARTICIPANT-LEVEL PREDICTION
# ============================================================

st.markdown("## 1. MRI input and prediction")
st.markdown(
    """
    Upload **exactly 10 MRI slices belonging to one participant**. You can upload
    ten JPG/JPEG images, or one `.pt` tensor with shape `[10, 1, 224, 224]`.
    Do not upload slices from different participants or the complete dataset tensor.
    """
)

input_method = st.radio(
    "Select input format",
    ["Upload 10 JPG/JPEG slices", "Upload one preprocessed .pt tensor"],
    horizontal=True,
)

slice_tensor = None
uploaded_files = None

if input_method == "Upload 10 JPG/JPEG slices":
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
                    st.image(preview, caption=f"Slice {i + 1}", use_container_width=True)
                    file.seek(0)

else:
    uploaded_pt = st.file_uploader(
        "Upload one participant-level .pt tensor",
        type=["pt"],
        accept_multiple_files=False,
        help="Expected shape: [10, 1, 224, 224].",
    )

    if uploaded_pt is not None:
        st.caption(f"Selected file: {uploaded_pt.name}")

predict_button = st.button("Run participant-level prediction", type="primary", use_container_width=True)

if predict_button:
    try:
        if input_method == "Upload 10 JPG/JPEG slices":
            if not uploaded_files or len(uploaded_files) != 10:
                st.error("Please select exactly 10 JPG/JPEG images before running prediction.")
                st.stop()
            slice_tensor = load_image_uploads(uploaded_files)
        else:
            if uploaded_pt is None:
                st.error("Please upload a .pt tensor before running prediction.")
                st.stop()
            slice_tensor = load_pt_upload(uploaded_pt)

        model = load_model(str(MODEL_PATH))
        predicted_class, confidence, probabilities = predict_participant(model, slice_tensor)

        st.markdown("### Prediction details")
        col1, col2, col3 = st.columns(3)
        predicted_label = (
            "CDR = 0 · Cognitively normal category"
            if predicted_class == 0
            else "CDR ≥ 0.5 · CDR-positive impairment category"
        )
        col1.metric("Predicted category", "CDR = 0" if predicted_class == 0 else "CDR ≥ 0.5")
        col2.metric("Prediction confidence", f"{confidence * 100:.2f}%")
        col3.metric("Slices analysed", "10")

        if predicted_class == 0:
            st.markdown(
                f'<div class="result-normal"><b>Model output:</b> {predicted_label}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-positive"><b>Model output:</b> {predicted_label}</div>',
                unsafe_allow_html=True,
            )

        probability_df = pd.DataFrame(
            {
                "CDR category": ["CDR = 0", "CDR ≥ 0.5"],
                "Mean predicted probability": probabilities,
            }
        )
        st.markdown("#### Mean class probabilities")
        st.bar_chart(probability_df.set_index("CDR category"))
        st.caption(
            "The participant-level probabilities are calculated by averaging the "
            "class probabilities from the 10 uploaded slices. The displayed confidence "
            "is the probability assigned to the predicted category."
        )

    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
        st.warning(
            "Check that the checkpoint matches the CNN architecture in this app, "
            "and that the uploaded tensor was prepared using the same preprocessing "
            "as the training data."
        )


# ============================================================
# 9. STATISTICAL RESULTS FROM THE CSV FILES
# ============================================================

st.markdown("---")
st.markdown("## 2. Experimental results and statistical curves")
st.markdown(
    "The following plots and tables are generated from the CSV files placed beside "
    "`app.py`. They summarise training behaviour, internal validation, and reciprocal "
    "cross-dataset evaluation."
)

history1 = load_csv(CSV_FILES["Training history – Experiment 1"])
history2 = load_csv(CSV_FILES["Training history – Experiment 2"])
internal1 = load_csv(CSV_FILES["Internal validation – Experiment 1"])
internal2 = load_csv(CSV_FILES["Internal validation – Experiment 2"])
cross1 = load_csv(CSV_FILES["Cross-dataset validation – Experiment 1"])
cross2 = load_csv(CSV_FILES["Cross-dataset validation – Experiment 2"])
metrics1 = load_csv(CSV_FILES["Metrics – Experiment 1"])
metrics2 = load_csv(CSV_FILES["Metrics – Experiment 2"])

with st.expander("Training and validation curves", expanded=True):
    st.markdown("### Experiment 1 · OASIS-1 training")
    if history1 is not None:
        plot_training_history(history1, "Experiment 1 — OASIS-1 training")
    else:
        st.warning(f"Missing file: {CSV_FILES['Training history – Experiment 1'].name}")

    st.markdown("### Experiment 2 · OASIS-2 training")
    if history2 is not None:
        plot_training_history(history2, "Experiment 2 — OASIS-2 training")
    else:
        st.warning(f"Missing file: {CSV_FILES['Training history – Experiment 2'].name}")


with st.expander("Internal validation results", expanded=True):
    left, right = st.columns(2)
    with left:
        st.markdown("### Experiment 1")
        plot_validation_results(internal1, "Experiment 1 internal validation")
    with right:
        st.markdown("### Experiment 2")
        plot_validation_results(internal2, "Experiment 2 internal validation")


with st.expander("Cross-dataset validation results", expanded=True):
    left, right = st.columns(2)
    with left:
        st.markdown("### Experiment 1 · OASIS-1 → OASIS-2")
        plot_validation_results(cross1, "OASIS-1 to OASIS-2")
    with right:
        st.markdown("### Experiment 2 · OASIS-2 → OASIS-1")
        plot_validation_results(cross2, "OASIS-2 to OASIS-1")


with st.expander("Overall performance metric comparison", expanded=True):
    st.markdown(
        "This comparison is generated from `metrics_e01.csv` and `metrics_e02.csv`. "
        "The app recognises common metric column names such as accuracy, precision, "
        "recall, F1, and ROC-AUC."
    )
    plot_metric_comparison(metrics1, metrics2)


# ============================================================
# 10. EXPERIMENT DESCRIPTION
# ============================================================

st.markdown("---")
st.markdown("## 3. About the experiment")

st.markdown(
    """
    Two reciprocal experiments were conducted to examine whether a CNN trained on
    one OASIS dataset could generalise to the other dataset.

    **Experiment 1: OASIS-1 → OASIS-2**  
    The CNN was trained using OASIS-1 participants. Its performance was first
    assessed through participant-level internal validation and then evaluated on
    OASIS-2, which was not used during model training.

    **Experiment 2: OASIS-2 → OASIS-1**  
    A separately trained CNN was developed using OASIS-2 and evaluated on OASIS-1.
    This reverse direction provides a second view of cross-dataset generalization.

    For participant-level inference, the model processes 10 selected MRI slices and
    averages their predicted class probabilities to obtain one participant-level
    prediction. The experiment compares accuracy, precision, recall, F1-score, and
    ROC-AUC where these metrics are available in the supplied result files.
    """
)

st.markdown("### Interpretation")
st.markdown(
    """
    Differences between the two directions indicate that model performance can
    depend on the source and target dataset. Cross-dataset evaluation is useful for
    assessing generalization, but it does not update the model weights or
    automatically improve accuracy. These results should be interpreted as
    experimental findings rather than evidence of clinical readiness.
    """
)


# ============================================================
# 11. FOOTER
# ============================================================

st.markdown("---")
st.markdown(
    """
    <div style="
        background: linear-gradient(105deg, #173F6B, #2563A6);
        color: white;
        text-align: center;
        padding: 17px 12px;
        border-radius: 10px;
        border: 1px solid #174B80;
        margin-top: 14px;">
        <b>Brain MRI-Based Cognitive Decline Prediction System</b><br>
        <span style="font-size: 0.86rem; color: #EAF3FC;">
        Academic Project · CNN-Based MRI Classification · OASIS-1 and OASIS-2
        </span>
    </div>
    <p style="text-align:center; color:#64748B; font-size:0.78rem; margin-top:12px;">
    This application is intended for academic demonstration only and is not a
    substitute for professional medical assessment or clinical diagnosis.
    </p>
    """,
    unsafe_allow_html=True,
)
