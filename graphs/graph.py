import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data"
LABEL_TO_WASHERS = {"W0": 0, "W7": 7, "W11": 11}

# Robust column name finder
def pick_col(df, options):
    for col in df.columns:
        for opt in options:
            if opt.lower() == str(col).strip().lower():
                return col
    # fallback: contains match
    for col in df.columns:
        for opt in options:
            if opt.lower() in str(col).lower():
                return col
    raise ValueError(f"Could not find any of columns: {options}\nAvailable: {list(df.columns)}")

def rms(x):
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x * x)))

rms_by_label = {k: [] for k in LABEL_TO_WASHERS.keys()}

for label in LABEL_TO_WASHERS:
    folder = os.path.join(DATA_PATH, label)
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"WARNING: No files found for {label} at {folder}")
        continue

    for f in files:
        df = pd.read_csv(f)

        cx = pick_col(df, ["X (m/s^2)", "ax", "Accel X", "X"])
        cy = pick_col(df, ["Y (m/s^2)", "ay", "Accel Y", "Y"])
        cz = pick_col(df, ["Z (m/s^2)", "az", "Accel Z", "Z"])

        ax = df[cx].to_numpy(dtype=float)
        ay = df[cy].to_numpy(dtype=float)
        az = df[cz].to_numpy(dtype=float)

        mag = np.sqrt(ax*ax + ay*ay + az*az)
        rms_by_label[label].append(rms(mag))

# Compute mean/std per washer level
washers = []
means = []
stds = []

for label, w in LABEL_TO_WASHERS.items():
    vals = np.array(rms_by_label[label], dtype=float)
    if len(vals) == 0:
        continue
    washers.append(w)
    means.append(vals.mean())
    stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)

# Sort by washer count
order = np.argsort(washers)
washers = np.array(washers)[order]
means = np.array(means)[order]
stds = np.array(stds)[order]

print("Per-run RMS (m/s^2):")
for label, w in LABEL_TO_WASHERS.items():
    print(label, "washers=", w, "values=", [round(v, 3) for v in rms_by_label[label]])

plt.figure(figsize=(7.5, 5.0))
plt.errorbar(washers, means, yerr=stds, fmt="o-", capsize=5)
plt.xlabel("Washer count (M4 washers)")
plt.ylabel("RMS acceleration magnitude (m/s²)")
plt.title("RMS Vibration vs Eccentric Mass (from measured runs)")
plt.grid(True, alpha=0.3)

out_png = "rms_vs_washer_count.png"
out_pdf = "rms_vs_washer_count.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"\nSaved: {out_png} and {out_pdf}")