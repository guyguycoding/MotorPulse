import glob
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import joblib

# Config
DATA_ROOT = Path("dataset")
LABELS = ["W0", "W7", "W11"]

RANDOM_SEED = 42

# Window settings
WINDOW_SIZE = 200
STEP_SIZE = 200

# Sampling rate
FS = 100.0

# Frequency feature target
EXPECTED_ROT_FREQ_HZ = 11.5
ROT_FREQ_BAND_HALF_WIDTH = 1.0

# Output files
MODEL_FILE = "rf_imbalance_model.joblib"
FEATURE_COLS_FILE = "rf_imbalance_feature_cols.joblib" 
RESULTS_FILE = "wssef_results.txt"
FEATURE_IMPORTANCE_FILE = "wssef_feature_importance.csv"
CONFUSION_MATRIX_IMAGE = "wssef_confusion_matrix.png"
TRAIN_WINDOWS_FILE = "wssef_train_window_dataset.csv"
TEST_WINDOWS_FILE = "wssef_test_window_dataset.csv"
ALL_WINDOWS_FILE = "wssef_all_window_dataset.csv"

# Required CSV columns from phyphox export
X_COL = "X (m/s^2)"
Y_COL = "Y (m/s^2)"
Z_COL = "Z (m/s^2)"

# Feature extraction functions

def extract_time_features(signal: np.ndarray):
    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    peak_to_peak = np.max(signal) - np.min(signal)
    mean_abs = np.mean(np.abs(signal))
    max_abs = np.max(np.abs(signal))

    return {
        "rms": rms,
        "std": std,
        "peak_to_peak": peak_to_peak,
        "mean_abs": mean_abs,
        "max_abs": max_abs,
    }


def extract_frequency_features(signal: np.ndarray, fs: float):
    """
    FFT-based features.
    Uses real FFT because the signal is real-valued.
    """
    centered = signal - np.mean(signal)
    n = len(centered)

    yf = np.abs(rfft(centered))
    xf = rfftfreq(n, d=1.0 / fs)

    # Ignore 0 Hz when finding dominant frequency
    nonzero_mask = xf > 0
    xf_nz = xf[nonzero_mask]
    yf_nz = yf[nonzero_mask]

    if len(xf_nz) == 0:
        return {
            "dominant_freq": 0.0,
            "dominant_amp": 0.0,
            "rot_band_peak_freq": 0.0,
            "rot_band_peak_amp": 0.0,
            "spectral_energy": 0.0,
        }

    dominant_idx = np.argmax(yf_nz)
    dominant_freq = xf_nz[dominant_idx]
    dominant_amp = yf_nz[dominant_idx]

    band_mask = (
        (xf >= EXPECTED_ROT_FREQ_HZ - ROT_FREQ_BAND_HALF_WIDTH) &
        (xf <= EXPECTED_ROT_FREQ_HZ + ROT_FREQ_BAND_HALF_WIDTH)
    )

    if np.any(band_mask):
        band_x = xf[band_mask]
        band_y = yf[band_mask]
        band_peak_idx = np.argmax(band_y)
        rot_band_peak_freq = band_x[band_peak_idx]
        rot_band_peak_amp = band_y[band_peak_idx]
    else:
        rot_band_peak_freq = 0.0
        rot_band_peak_amp = 0.0

    spectral_energy = np.sum(yf_nz ** 2)

    return {
        "dominant_freq": dominant_freq,
        "dominant_amp": dominant_amp,
        "rot_band_peak_freq": rot_band_peak_freq,
        "rot_band_peak_amp": rot_band_peak_amp,
        "spectral_energy": spectral_energy,
    }


def extract_features(signal: np.ndarray, fs: float):
    feats = {}
    feats.update(extract_time_features(signal))
    feats.update(extract_frequency_features(signal, fs))
    return feats

# Data loading and windowing functions
def compute_magnitude(ax: np.ndarray, ay: np.ndarray, az: np.ndarray):
    return np.sqrt(ax ** 2 + ay ** 2 + az ** 2)


def load_windows_from_file(csv_path: str, label: str):
    """
    Returns a list of dict rows, where each row is one window with:
      - features
      - label
      - run_id
      - file_name
      - window_index
      - start_index
    """
    df = pd.read_csv(csv_path)

    required_cols = [X_COL, Y_COL, Z_COL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns {missing} in file: {csv_path}\n"
            f"Available columns: {list(df.columns)}"
        )

    ax = df[X_COL].values
    ay = df[Y_COL].values
    az = df[Z_COL].values

    magnitude = compute_magnitude(ax, ay, az)

    run_id = Path(csv_path).stem
    file_name = Path(csv_path).name

    rows = []
    window_index = 0

    for start in range(0, len(magnitude) - WINDOW_SIZE + 1, STEP_SIZE):
        window = magnitude[start:start + WINDOW_SIZE]
        feats = extract_features(window, FS)

        row = {
            "label": label,
            "run_id": run_id,
            "file_name": file_name,
            "window_index": window_index,
            "start_index": start,
        }
        row.update(feats)
        rows.append(row)
        window_index += 1

    return rows


def collect_runs():
    """
    Collect run-level file list from:
      dataset/W0/*.csv
      dataset/W7/*.csv
      dataset/W11/*.csv
    """
    missing_folders = []
    empty_folders = []

    for label in LABELS:
        folder = DATA_ROOT / label
        if not folder.exists():
            missing_folders.append(str(folder))
        else:
            files = sorted(glob.glob(str(folder / "*.csv")))
            if len(files) == 0:
                empty_folders.append(str(folder))

    if missing_folders:
        raise FileNotFoundError(
            f"The following label folders do not exist:\n"
            + "\n".join(f"  {f}" for f in missing_folders)
            + f"\nExpected structure: dataset/<label>/*.csv  (labels: {LABELS})"
        )

    if empty_folders:
        raise FileNotFoundError(
            f"The following label folders exist but contain no CSV files:\n"
            + "\n".join(f"  {f}" for f in empty_folders)
        )

    runs = []

    for label in LABELS:
        folder = DATA_ROOT / label
        files = sorted(glob.glob(str(folder / "*.csv")))

        print(f"{label} files: {len(files)} | example: {files[0]}")

        for f in files:
            runs.append({
                "label": label,
                "csv_path": f,
                "run_id": Path(f).stem,
                "file_name": Path(f).name,
            })

    print(f"\nTotal runs (files): {len(runs)}")
    return runs


def build_window_dataset_from_runs(runs):
    """
    Build a full window-level dataframe from a list of run dicts.
    """
    all_rows = []

    for run in runs:
        rows = load_windows_from_file(run["csv_path"], run["label"])
        all_rows.extend(rows)

    if not all_rows:
        return pd.DataFrame()

    return pd.DataFrame(all_rows)

# Train and evaluation functions
def get_feature_columns(df: pd.DataFrame):
    non_feature_cols = {"label", "run_id", "file_name", "window_index", "start_index"}
    return [c for c in df.columns if c not in non_feature_cols]


def save_confusion_matrix(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set_title("Confusion Matrix")
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    # Choose text colour based on cell brightness so numbers are always readable
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # First step: collect all runs (files) and their labels
    runs = collect_runs()

    # Second step: split runs into train and test sets, stratified by label
    run_labels = [r["label"] for r in runs]

    train_runs, test_runs = train_test_split(
        runs,
        test_size=0.33,
        random_state=RANDOM_SEED,
        stratify=run_labels
    )

    print(f"\nTrain runs: {len(train_runs)} | Test runs: {len(test_runs)}")

    print("\nTEST RUNS (held out):")
    for r in test_runs:
        print(f"  {r['label']}: {r['csv_path']}")

    # Third step: build window-level datasets
    df_train = build_window_dataset_from_runs(train_runs)
    df_test = build_window_dataset_from_runs(test_runs)

    if df_train.empty or df_test.empty:
        raise ValueError("Train or test window dataset is empty. Check your data and window settings.")

    df_all = pd.concat([df_train, df_test], ignore_index=True)

    df_train.to_csv(TRAIN_WINDOWS_FILE, index=False)
    df_test.to_csv(TEST_WINDOWS_FILE, index=False)
    df_all.to_csv(ALL_WINDOWS_FILE, index=False)

    print(f"\nSaved train window dataset to: {TRAIN_WINDOWS_FILE}")
    print(f"Saved test window dataset to:  {TEST_WINDOWS_FILE}")
    print(f"Saved all window dataset to:   {ALL_WINDOWS_FILE}")

    print(f"\nTotal samples (windows): {len(df_all)}")
    print(f"Train windows: {len(df_train)} | Test windows: {len(df_test)}")

    # Fourth step: identify feature columns and prepare X/y
    feature_cols = get_feature_columns(df_train)

    X_train = df_train[feature_cols].values
    y_train = df_train["label"].values

    X_test = df_test[feature_cols].values
    y_test = df_test["label"].values

    # Fifth step: train Random Forest and save model + feature column order
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_SEED,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_FILE)

    joblib.dump(feature_cols, FEATURE_COLS_FILE)

    print(f"\nSaved trained model to:        {MODEL_FILE}")
    print(f"Saved feature column order to: {FEATURE_COLS_FILE}")

    # Sixth step: evaluate on the held out test set
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\nTEST RUNS (held out):")
    for f, lab in test_runs:
        print(f"  {lab}: {f}")

    # Build window dataset from runs
    X_train, y_train = [], []
    for f, lab in train_runs:
        Xw = load_windows_from_file(f)
        X_train.extend(Xw)
        y_train.extend([lab] * len(Xw))

    X_test, y_test = [], []
    for f, lab in test_runs:
        Xw = load_windows_from_file(f)
        X_test.extend(Xw)
        y_test.extend([lab] * len(Xw))

    X_train = np.array(X_train)
    X_test  = np.array(X_test)
    y_train = np.array(y_train)
    y_test  = np.array(y_test)

    print(f"\nTotal samples (windows): {len(X_train) + len(X_test)}")
    print(f"Train windows: {len(X_train)} | Test windows: {len(X_test)}")

    # Model
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_SEED
    )
    model.fit(X_train, y_train)

    joblib.dump(model, "model.joblib")
    print("Saved trained model to model.joblib")

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Baseline the random guess accuracy (for ref)
    baseline = 1.0 / len(LABELS)

    report = classification_report(y_test, y_pred, digits=3)
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    save_confusion_matrix(cm, LABELS, CONFUSION_MATRIX_IMAGE)
    print(f"Saved confusion matrix image to: {CONFUSION_MATRIX_IMAGE}")

    feature_importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    feature_importance_df.to_csv(FEATURE_IMPORTANCE_FILE, index=False)
    print(f"Saved feature importances to: {FEATURE_IMPORTANCE_FILE}")

    # Seventh step: write comprehensive results summary
    train_run_summary = pd.DataFrame(train_runs)
    test_run_summary = pd.DataFrame(test_runs)

    out = []
    out.append("WSSEF Vibration Imbalance Classifier Results")
    out.append("=" * 50)
    out.append(f"Labels: {LABELS}")
    out.append(f"Window size: {WINDOW_SIZE}")
    out.append(f"Step size: {STEP_SIZE}")
    out.append(f"Sampling rate (FS): {FS}")
    out.append(f"Expected rotational frequency target: {EXPECTED_ROT_FREQ_HZ} Hz")
    out.append("")
    out.append("Train/Test split was done at the RUN level, not the window level.")
    out.append("This prevents data leakage because all windows from one recording stay together.")
    out.append("")
    out.append(f"Number of train runs: {len(train_runs)}")
    out.append(f"Number of test runs: {len(test_runs)}")
    out.append(f"Train windows: {len(df_train)}")
    out.append(f"Test windows: {len(df_test)}")
    out.append(f"Total windows: {len(df_all)}")
    out.append("")
    out.append(f"Accuracy: {acc:.3f}")
    out.append(f"Random-guess baseline: {baseline:.3f}")
    out.append("")
    out.append("Feature columns used:")
    for c in feature_cols:
        out.append(f"  - {c}")

    out.append("")
    out.append("Confusion Matrix (rows=true, cols=pred):")
    out.append("Labels order: " + str(LABELS))
    out.append(str(cm))

    out.append("")
    out.append("Classification Report:")
    out.append(report)

    out.append("")
    out.append("Held-out test runs:")
    for _, row in test_run_summary.iterrows():
        out.append(f"  {row['label']}: {row['csv_path']}")

    out.append("")
    out.append("Top Feature Importances:")
    for _, row in feature_importance_df.head(10).iterrows():
        out.append(f"  {row['feature']}: {row['importance']:.4f}")

    text = "\n".join(out)

    print("\n" + text)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\nSaved results to: {RESULTS_FILE}")


# Prediction function for new CSV files
def predict_csv(csv_file):
    print("Loading trained ML model...")
    model = joblib.load(MODEL_FILE)

    feature_cols = joblib.load(FEATURE_COLS_FILE)

    inferred_label = None
    for label in LABELS:
        if f"/{label}/" in csv_file.replace("\\", "/"):
            inferred_label = label
            break

    rows = load_windows_from_file(csv_file, inferred_label if inferred_label else "UNKNOWN")
    if not rows:
        raise ValueError("No valid windows were created from this CSV.")

    df_pred = pd.DataFrame(rows)

    # Use the saved column order, not whatever order df_pred happens to have
    X = df_pred[feature_cols].values

    preds = model.predict(X)
    probs = model.predict_proba(X)

    values, counts = np.unique(preds, return_counts=True)
    prediction = values[np.argmax(counts)]

    avg_prob = probs.mean(axis=0)
    class_index = list(model.classes_).index(prediction)
    confidence = avg_prob[class_index]

    print("\nMACHINE LEARNING PREDICTION")
    print(f"File: {csv_file}")
    print(f"Windows analyzed: {len(df_pred)}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence * 100:.1f}%")
    print("\nClass probabilities:")
    for label, p in zip(model.classes_, avg_prob):
        print(f"  {label}: {p * 100:.1f}%")


# Main
def main():
    train_and_evaluate()


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        csv_file = sys.argv[1]
        predict_csv(csv_file)
    else:
        main()