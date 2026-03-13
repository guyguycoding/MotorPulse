import os, glob, random
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

import joblib

import time

DATA_PATH = "dataset"
LABELS = ["W0", "W7", "W11"]

WINDOW_SIZE = 200
STEP_SIZE = 200
RANDOM_SEED = 42
RESULTS_TXT = "results.txt"

def extract_features(signal: np.ndarray):
    rms = np.sqrt(np.mean(signal**2))
    std = np.std(signal)
    peak_to_peak = np.max(signal) - np.min(signal)
    return [rms, std, peak_to_peak]

def load_windows_from_file(csv_path: str):
    df = pd.read_csv(csv_path)

    ax = df["X (m/s^2)"].values
    ay = df["Y (m/s^2)"].values
    az = df["Z (m/s^2)"].values

    magnitude = np.sqrt(ax**2 + ay**2 + az**2)

    Xw = []
    for start in range(0, len(magnitude) - WINDOW_SIZE + 1, STEP_SIZE):
        window = magnitude[start:start + WINDOW_SIZE]
        Xw.append(extract_features(window))
    return Xw

def predict_csv(csv_file):

    print("Loading trained ML model...")
    model = joblib.load("model.joblib")

    print("\nProcessing CSV:", csv_file)
    print("Analyzing vibration", end="", flush=True)

    # small demo delay
    for _ in range(4):
        time.sleep(0.5)
        print(".", end="", flush=True)

    print("\n")

    X = load_windows_from_file(csv_file)
    X = np.array(X)

    preds = model.predict(X)
    probs = model.predict_proba(X)

    # majority vote
    values, counts = np.unique(preds, return_counts=True)
    prediction = values[np.argmax(counts)]

    # average probabilities across windows
    avg_prob = probs.mean(axis=0)

    class_index = list(model.classes_).index(prediction)
    confidence = avg_prob[class_index]

    print(" MACHINE LEARNING PREDICTION")
    print("File:", csv_file)
    print("Prediction:", prediction)
    print(f"Confidence: {confidence*100:.1f}%")
    print("\nClass probabilities:")

    for label, p in zip(model.classes_, avg_prob):
        print(f"  {label}: {p*100:.1f}%")

def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Collect runs, files,  by label
    runs = []  # list of: filepath, label
    for label in LABELS:
        folder = os.path.join(DATA_PATH, label)
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))
        print(f"{label} files: {len(files)} example: {files[0] if files else 'NONE'}")
        for f in files:
            runs.append((f, label))

    print(f"Total runs (files): {len(runs)}")

    # Run level train/test split
    run_labels = [lab for _, lab in runs]
    train_runs, test_runs = train_test_split(
        runs,
        test_size=0.33,
        random_state=RANDOM_SEED,
        stratify=run_labels
    )

    print(f"\nTrain runs: {len(train_runs)} | Test runs: {len(test_runs)}")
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

    out = []
    out.append("Vibration Classifier Results")
    out.append(f"Labels: {LABELS}")
    out.append(f"WINDOW_SIZE={WINDOW_SIZE}, STEP_SIZE={STEP_SIZE}")
    out.append(f"Accuracy: {acc:.3f}")
    out.append(f"Random-guess baseline: {baseline:.3f}")
    out.append("\nConfusion Matrix (rows=true, cols=pred):")
    out.append("Labels order: " + str(LABELS))
    out.append(str(cm))
    out.append("\nClassification Report:")
    out.append(report)

    text = "\n".join(out)
    print("\n" + text)

    with open(RESULTS_TXT, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\nSaved results to: {RESULTS_TXT}")

if __name__ == "__main__":

    import sys

    # if a csv file is provided then run prediction
    if len(sys.argv) == 2:
        csv_file = sys.argv[1]
        predict_csv(csv_file)
    else:
        main()