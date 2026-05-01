"""
vector_rdp_diagnostic.py
───────────────────────────────────────────────────────────────────────────────
Physics-based motor imbalance analysis using a few-shot healthy baseline.

This is NOT a machine-learning classifier.

Core idea
─────────
A motor first provides its own healthy baseline run(s). Future runs are compared
against that baseline using physically interpretable quantities.

Main quantities
───────────────
1. Vector 1× energy growth:
   E1_vector = E1_X + E1_Y + E1_Z

   Rv = E1_vector / median healthy E1_vector
   S  = log10(Rv)

   Meaning:
   How much the motor's rotation-synchronous vibration energy grew compared
   with its own healthy baseline.

2. Harmonic concentration:
   p1 = E1_vector / total vector spectral energy in the analysis band

   Meaning:
   Whether the vibration energy is concentrated at the 1× rotational component.

3. Directional redistribution:
   axis fractions:
       fx = E1_X / E1_vector
       fy = E1_Y / E1_vector
       fz = E1_Z / E1_vector

   Directional shift:
       DR = L1 distance between current axis-fraction vector and healthy median
          = |fx-fx0| + |fy-fy0| + |fz-fz0|

   Meaning:
   Whether the same 1× vibration has changed its multi-axis distribution.
   This is baseline-relative, so it does not assume a universal axis direction.

4. Persistence:
   P = 1 - IQR(p1_windows) / median(p1_windows)

   Meaning:
   Whether 1× concentration remains stable over time.

Expected folder:
    data/
      W0/
      W7/
      W11/

Outputs:
    vector_rdp_trial_summary.csv
    vector_rdp_window_debug.csv
    vector_rdp_summary_plots.png
    vector_rdp_realtime_trace.png
"""

from __future__ import annotations

import logging
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# Logging
logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
log = logging.getLogger("vector_rdp")


# Config
@dataclass
class Config:
    data_root: Path = Path("data")
    conditions: Tuple[str, ...] = ("W0", "W7", "W11")
    baseline_condition: str = "W0"

    # Windowing for persistence/real-time analysis
    window_samples: int = 256
    window_overlap: float = 0.5
    min_windows: int = 3

    # Frequency search
    f1_search_band: Tuple[float, float] = (5.0, 40.0)
    harmonic_bw_fraction: float = 0.10
    analysis_max_harmonic: float = 4.0

    # Evidence bands are baseline-derived.
    # k=3 means "outside a robust healthy tolerance band."
    robust_k: float = 3.0

    # P is a confidence modifier
    P_threshold: float = 0.70

    # Output
    out_trial_csv: str = "vector_rdp_trial_summary.csv"
    out_window_csv: str = "vector_rdp_window_debug.csv"
    out_summary_png: str = "vector_rdp_summary_plots.png"
    out_realtime_png: str = "vector_rdp_realtime_trace.png"


CFG = Config()


# Data classes
@dataclass
class Baseline:
    median_E1_vector: float
    iqr_E1_vector: float

    median_p1: float
    iqr_p1: float

    median_axis_frac: np.ndarray
    axis_frac_iqr: np.ndarray

    median_DR: float
    iqr_DR: float

    median_f1: float

    R_threshold: float
    p1_threshold: float
    DR_threshold: float


@dataclass
class WindowMetrics:
    condition: str
    trial: str
    window_idx: int

    f1_hz: float
    E1_X: float
    E1_Y: float
    E1_Z: float
    E1_vector: float

    p1: float
    fx: float
    fy: float
    fz: float
    DR: float

    Rv: float = np.nan
    S: float = np.nan


@dataclass
class TrialSummary:
    condition: str
    trial: str
    n_windows: int

    f1_hz: float

    median_E1_vector: float
    median_Rv: float
    median_S: float

    median_p1: float
    P: float

    fx: float
    fy: float
    fz: float
    DR: float

    diagnosis: str
    severity_statement: str
    explanation: str

    baseline_E1_vector: float
    baseline_axis_x: float
    baseline_axis_y: float
    baseline_axis_z: float
    baseline_p1: float


# Loading
def _find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        for lc, original in lower_map.items():
            if cand.lower() in lc:
                return original
    return None


def load_csv(path: Path) -> Optional[Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load phyphox-style CSV and return t, fs, x, y, z with DC removed.
    """
    try:
        df = pd.read_csv(path).dropna(how="all")
    except Exception as exc:
        log.warning("Could not read %s: %s", path.name, exc)
        return None

    cols = df.columns.tolist()

    time_col = _find_column(cols, ["Time", "time", "timestamp", "t"])
    x_col = _find_column(cols, ["X", "x"])
    y_col = _find_column(cols, ["Y", "y"])
    z_col = _find_column(cols, ["Z", "z"])

    if time_col is None or x_col is None or y_col is None or z_col is None:
        log.warning(
            "%s: missing required columns. Found time=%s X=%s Y=%s Z=%s",
            path.name, time_col, x_col, y_col, z_col
        )
        return None

    t = pd.to_numeric(df[time_col], errors="coerce").to_numpy()
    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy()
    z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()

    valid = np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if valid.sum() < 10:
        log.warning("%s: too few valid samples.", path.name)
        return None

    t, x, y, z = t[valid], x[valid], y[valid], z[valid]
    t = t - t[0]

    dt = np.median(np.diff(t))
    if dt <= 0:
        log.warning("%s: bad timestamps.", path.name)
        return None

    fs = 1.0 / dt

    # Warning only. For 11.5 Hz and first 3 harmonics, ~100 Hz is usable.
    if fs < 80:
        log.warning("%s: sample rate %.1f Hz may be too low.", path.name, fs)

    x = x - np.mean(x)
    y = y - np.mean(y)
    z = z - np.mean(z)

    return t, fs, x, y, z


def load_condition(condition: str) -> List[Tuple[str, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]]:
    folder = CFG.data_root / condition
    if not folder.exists():
        log.warning("Missing folder: %s", folder)
        return []

    out = []
    for path in sorted(folder.glob("*.csv")):
        loaded = load_csv(path)
        if loaded is None:
            continue
        t, fs, x, y, z = loaded
        out.append((path.stem, t, fs, x, y, z))
        log.info("Loaded %-35s fs=%6.2f Hz n=%d", path.name, fs, len(t))
    return out


# Signal processing
def fft_power(signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(signal)
    win = hann(n)
    freqs = rfftfreq(n, 1 / fs)
    power = np.abs(rfft(signal * win)) ** 2 / np.sum(win ** 2)
    return freqs, power


def parabolic_peak(freqs: np.ndarray, power: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(power) - 1:
        return float(freqs[idx])

    alpha = power[idx - 1]
    beta = power[idx]
    gamma = power[idx + 1]
    denom = alpha - 2 * beta + gamma

    if abs(denom) < 1e-20:
        return float(freqs[idx])

    offset = 0.5 * (alpha - gamma) / denom
    return float(freqs[idx] + offset * (freqs[1] - freqs[0]))


def detect_f1_vector(x: np.ndarray, y: np.ndarray, z: np.ndarray, fs: float) -> float:
    """
    Detect f1 from full-trial vector power spectrum:
        Pvec = Px + Py + Pz
    """
    fx, px = fft_power(x, fs)
    _, py = fft_power(y, fs)
    _, pz = fft_power(z, fs)

    pvec = px + py + pz

    lo, hi = CFG.f1_search_band
    hi = min(hi, fs / 2)

    mask = (fx >= lo) & (fx <= hi)
    if not mask.any():
        raise ValueError("f1 search band is empty.")

    local_idx = int(np.argmax(pvec[mask]))
    global_idx = int(np.where(mask)[0][local_idx])
    return parabolic_peak(fx, pvec, global_idx)


def band_energy(freqs: np.ndarray, power: np.ndarray, center: float, bw: float) -> float:
    mask = (freqs >= center - bw) & (freqs <= center + bw)
    return float(np.sum(power[mask])) if mask.any() else 0.0


def vector_window_metrics(
    condition: str,
    trial: str,
    window_idx: int,
    f1: float,
    fs: float,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    baseline: Optional[Baseline],
) -> WindowMetrics:
    freqs, px = fft_power(x, fs)
    _, py = fft_power(y, fs)
    _, pz = fft_power(z, fs)

    bw = CFG.harmonic_bw_fraction * f1

    E1_X = band_energy(freqs, px, f1, bw)
    E1_Y = band_energy(freqs, py, f1, bw)
    E1_Z = band_energy(freqs, pz, f1, bw)
    E1_vector = E1_X + E1_Y + E1_Z

    pvec = px + py + pz
    analysis_hi = min(CFG.analysis_max_harmonic * f1, fs / 2)
    analysis_mask = (freqs >= CFG.f1_search_band[0]) & (freqs <= analysis_hi)
    total_vector_energy = float(np.sum(pvec[analysis_mask]))

    p1 = E1_vector / total_vector_energy if total_vector_energy > 1e-30 else np.nan

    if E1_vector > 1e-30:
        fx = E1_X / E1_vector
        fy = E1_Y / E1_vector
        fz = E1_Z / E1_vector
    else:
        fx = fy = fz = np.nan

    if baseline is not None and np.all(np.isfinite([fx, fy, fz])):
        current_frac = np.array([fx, fy, fz])
        DR = float(np.sum(np.abs(current_frac - baseline.median_axis_frac)))
    else:
        DR = np.nan

    Rv = S = np.nan
    if baseline is not None and baseline.median_E1_vector > 1e-30 and E1_vector > 0:
        Rv = E1_vector / baseline.median_E1_vector
        S = np.log10(Rv)

    return WindowMetrics(
        condition=condition,
        trial=trial,
        window_idx=window_idx,
        f1_hz=f1,
        E1_X=E1_X,
        E1_Y=E1_Y,
        E1_Z=E1_Z,
        E1_vector=E1_vector,
        p1=p1,
        fx=fx,
        fy=fy,
        fz=fz,
        DR=DR,
        Rv=Rv,
        S=S,
    )


def analyse_trial(
    condition: str,
    trial: str,
    t: np.ndarray,
    fs: float,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    baseline: Optional[Baseline],
) -> List[WindowMetrics]:
    f1 = detect_f1_vector(x, y, z, fs)

    hop = int(CFG.window_samples * (1 - CFG.window_overlap))
    starts = list(range(0, len(t) - CFG.window_samples + 1, hop))

    if len(starts) < CFG.min_windows:
        log.warning("%s/%s: too few windows (%d).", condition, trial, len(starts))
        return []

    rows = []
    for i, s in enumerate(starts):
        e = s + CFG.window_samples
        rows.append(
            vector_window_metrics(
                condition=condition,
                trial=trial,
                window_idx=i,
                f1=f1,
                fs=fs,
                x=x[s:e],
                y=y[s:e],
                z=z[s:e],
                baseline=baseline,
            )
        )

    return rows

# Baseline and aggregation
def iqr(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    q25, q75 = np.percentile(values, [25, 75])
    return float(q75 - q25)


def robust_threshold_high(median: float, spread_iqr: float, k: float = CFG.robust_k) -> float:
    return float(median + k * spread_iqr)


def compute_persistence(p1_values: np.ndarray) -> float:
    valid = p1_values[np.isfinite(p1_values)]
    if len(valid) < 2:
        return np.nan
    med = np.median(valid)
    if med < 1e-12:
        return np.nan
    return float(1 - iqr(valid) / med)


def build_baseline(w0_data) -> Baseline:
    all_windows: List[WindowMetrics] = []

    for trial, t, fs, x, y, z in w0_data:
        rows = analyse_trial("W0", trial, t, fs, x, y, z, baseline=None)
        all_windows.extend(rows)

    if not all_windows:
        log.error("No usable W0 windows; cannot build baseline.")
        sys.exit(1)

    E1 = np.array([w.E1_vector for w in all_windows])
    p1 = np.array([w.p1 for w in all_windows])
    f1 = np.array([w.f1_hz for w in all_windows])
    fracs = np.array([[w.fx, w.fy, w.fz] for w in all_windows])

    median_E1 = float(np.median(E1))
    iqr_E1 = iqr(E1)

    median_p1 = float(np.median(p1))
    iqr_p1 = iqr(p1)

    median_frac = np.median(fracs, axis=0)
    axis_frac_iqr = np.percentile(fracs, 75, axis=0) - np.percentile(fracs, 25, axis=0)

    # Baseline directional redistribution values: compare W0 windows to W0 median.
    baseline_DR = np.sum(np.abs(fracs - median_frac), axis=1)
    median_DR = float(np.median(baseline_DR))
    iqr_DR = iqr(baseline_DR)

    # Since Rv is normalized by baseline median, W0 R distribution has median ~1.
    # Convert E1 spread into R spread.
    R_iqr = iqr_E1 / median_E1 if median_E1 > 1e-30 else np.nan

    baseline = Baseline(
        median_E1_vector=median_E1,
        iqr_E1_vector=iqr_E1,

        median_p1=median_p1,
        iqr_p1=iqr_p1,

        median_axis_frac=median_frac,
        axis_frac_iqr=axis_frac_iqr,

        median_DR=median_DR,
        iqr_DR=iqr_DR,

        median_f1=float(np.median(f1)),

        R_threshold=float(1 + CFG.robust_k * R_iqr),
        p1_threshold=robust_threshold_high(median_p1, iqr_p1),
        DR_threshold=robust_threshold_high(median_DR, iqr_DR),
    )

    log.info(
        "Baseline: E1v_med=%.4g, p1_med=%.3f, axis_med=[%.3f %.3f %.3f]",
        baseline.median_E1_vector,
        baseline.median_p1,
        *baseline.median_axis_frac
    )
    log.info(
        "Baseline evidence bands: R>=%.3f, p1>=%.3f, DR>=%.3f",
        baseline.R_threshold,
        baseline.p1_threshold,
        baseline.DR_threshold
    )

    return baseline

def interpret_severity(S: float, Rv: float) -> str:
    if not np.isfinite(S) or not np.isfinite(Rv):
        return "Severity not assessed"

    if S < 0.3:
        return "Baseline-level synchronous vibration"
    elif S < 1.0:
        return "Mild baseline-relative growth"
    elif S < 2.0:
        return "Strong baseline-relative growth"
    else:
        return "Extreme baseline-relative growth"

def summarize_trial(condition: str, trial: str, windows: List[WindowMetrics], baseline: Baseline) -> TrialSummary:
    def med(attr: str) -> float:
        vals = np.array([getattr(w, attr) for w in windows])
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if len(vals) else np.nan

    E1v = med("E1_vector")
    Rv = med("Rv")
    S = med("S")
    p1 = med("p1")
    P = compute_persistence(np.array([w.p1 for w in windows]))

    fx = med("fx")
    fy = med("fy")
    fz = med("fz")
    DR = med("DR")
    f1 = med("f1_hz")

    if condition == CFG.baseline_condition:
        diagnosis = "Healthy baseline reference"
        severity_statement = "Baseline level"
        explanation = (
            f"Healthy reference. f1≈{f1:.2f} Hz. "
            f"Vector 1× energy and axis distribution define this motor's baseline."
        )
    else:
        growth = np.isfinite(Rv) and Rv >= baseline.R_threshold
        concentration = np.isfinite(p1) and p1 >= baseline.p1_threshold
        redistribution = np.isfinite(DR) and DR >= baseline.DR_threshold
        stable = np.isfinite(P) and P >= CFG.P_threshold

        if growth:
            supporting_evidence = 0
            evidence_notes = []

            if concentration:
                    supporting_evidence += 1
                    evidence_notes.append("high 1× concentration")

            if redistribution:
                    supporting_evidence += 1
                    evidence_notes.append("directional redistribution")

            if stable:
                    supporting_evidence += 1
                    evidence_notes.append("stable persistence")

            if supporting_evidence >= 2:
                    diagnosis = "Evidence supports rotational imbalance"
            else:
                    diagnosis = "Probable rotational imbalance; supporting evidence is weaker"

            if redistribution:
                    diagnosis += " with directional redistribution"

            if not stable:
                    diagnosis += " with temporal variability"

            severity_statement = (
                    f"Severity fingerprint: magnitude S={S:.2f} "
                    f"({Rv:.1f}× baseline vector 1× energy), "
                    f"structural redistribution DR={DR:.3f}"
                )

            explanation = (
                    f"Healthy baseline: vector 1× energy={baseline.median_E1_vector:.4g}, "
                    f"axis fractions [X,Y,Z]=["
                    f"{baseline.median_axis_frac[0]:.3f},"
                    f"{baseline.median_axis_frac[1]:.3f},"
                    f"{baseline.median_axis_frac[2]:.3f}], "
                    f"p1={baseline.median_p1:.3f}. "
                    f"Current trial: vector 1× energy increased to {Rv:.1f}× baseline "
                    f"(S={S:.2f}). "
                    f"1× concentration p1={p1:.3f}. "
                    f"Directional redistribution DR={DR:.3f}, meaning the multi-axis "
                    f"1× energy fingerprint shifted away from the healthy baseline. "
                    f"Current axis fractions [X,Y,Z]=[{fx:.3f},{fy:.3f},{fz:.3f}]. "
                    f"Persistence P={P:.3f}. "
                    f"Supporting evidence count = {supporting_evidence}/3 "
                    f"({', '.join(evidence_notes) if evidence_notes else 'none'})."
                )
        else:
                diagnosis = "No evidence of rotational imbalance"
                severity_statement = "Near baseline"
                explanation = (
                    f"Vector 1× growth Rv={Rv:.2f}; this remains within the healthy baseline range."
                )

    return TrialSummary(
        condition=condition,
        trial=trial,
        n_windows=len(windows),
        f1_hz=f1,
        median_E1_vector=E1v,
        median_Rv=Rv,
        median_S=S,
        median_p1=p1,
        P=P,
        fx=fx,
        fy=fy,
        fz=fz,
        DR=DR,
        diagnosis=diagnosis,
        severity_statement=severity_statement,
        explanation=explanation,
        baseline_E1_vector=baseline.median_E1_vector,
        baseline_axis_x=baseline.median_axis_frac[0],
        baseline_axis_y=baseline.median_axis_frac[1],
        baseline_axis_z=baseline.median_axis_frac[2],
        baseline_p1=baseline.median_p1,
    )


# Outputs
def write_window_csv(all_windows: List[WindowMetrics]):
    rows = []
    for w in all_windows:
        rows.append({
            "condition": w.condition,
            "trial": w.trial,
            "window": w.window_idx,
            "f1_hz": w.f1_hz,
            "E1_X": w.E1_X,
            "E1_Y": w.E1_Y,
            "E1_Z": w.E1_Z,
            "E1_vector": w.E1_vector,
            "p1": w.p1,
            "fx": w.fx,
            "fy": w.fy,
            "fz": w.fz,
            "DR": w.DR,
            "Rv": w.Rv,
            "S": w.S,
        })
    pd.DataFrame(rows).to_csv(CFG.out_window_csv, index=False)


def write_trial_csv(summaries: List[TrialSummary]):
    rows = []
    for s in summaries:
        rows.append({
            "condition": s.condition,
            "trial": s.trial,
            "n_windows": s.n_windows,
            "f1_hz": s.f1_hz,
            "median_E1_vector": s.median_E1_vector,
            "median_Rv": s.median_Rv,
            "median_S": s.median_S,
            "median_p1": s.median_p1,
            "P": s.P,
            "fx": s.fx,
            "fy": s.fy,
            "fz": s.fz,
            "DR": s.DR,
            "diagnosis": s.diagnosis,
            "severity_statement": s.severity_statement,
            "explanation": s.explanation,
            "baseline_E1_vector": s.baseline_E1_vector,
            "baseline_axis_x": s.baseline_axis_x,
            "baseline_axis_y": s.baseline_axis_y,
            "baseline_axis_z": s.baseline_axis_z,
            "baseline_p1": s.baseline_p1,
        })
    pd.DataFrame(rows).to_csv(CFG.out_trial_csv, index=False)


def plot_summary(summaries: List[TrialSummary], baseline: Baseline):
    df = pd.DataFrame([s.__dict__ for s in summaries])

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    colors = {"W0": "tab:green", "W7": "tab:orange", "W11": "tab:red"}

    def scatter_by_condition(ax, xcol, ycol, xlabel, ylabel, title):
        for cond, sub in df.groupby("condition"):
            ax.scatter(sub[xcol], sub[ycol], s=80, label=cond, color=colors.get(cond))
            for _, r in sub.iterrows():
                ax.text(r[xcol], r[ycol], r["trial"].replace("_24V",""), fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    ax1 = fig.add_subplot(gs[0,0])
    for cond, sub in df.groupby("condition"):
        ax1.scatter([cond]*len(sub), sub["median_S"], color=colors.get(cond), s=70)
    ax1.set_title("Continuous severity: S = log10(Rv)")
    ax1.set_ylabel("S")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = fig.add_subplot(gs[0,1])
    for cond, sub in df.groupby("condition"):
        ax2.scatter([cond]*len(sub), sub["median_p1"], color=colors.get(cond), s=70)
    ax2.axhline(baseline.p1_threshold, linestyle="--", label="baseline p1 band")
    ax2.set_title("1× concentration")
    ax2.set_ylabel("median p1")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(gs[0,2])
    for cond, sub in df.groupby("condition"):
        ax3.scatter([cond]*len(sub), sub["DR"], color=colors.get(cond), s=70)
    ax3.axhline(baseline.DR_threshold, linestyle="--", label="baseline DR band")
    ax3.set_title("Directional redistribution")
    ax3.set_ylabel("DR = L1 axis-fraction shift")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend()

    ax4 = fig.add_subplot(gs[1,0])
    scatter_by_condition(
        ax4, "median_S", "DR",
        "S = log10(Rv)", "DR",
        "Magnitude vs directional redistribution"
    )

    ax5 = fig.add_subplot(gs[1,1])
    x = np.arange(len(df))
    bottom = np.zeros(len(df))
    for col, label in [("fx", "X"), ("fy", "Y"), ("fz", "Z")]:
        ax5.bar(x, df[col], bottom=bottom, label=label)
        bottom += df[col].to_numpy()
    ax5.set_xticks(x)
    ax5.set_xticklabels(df["trial"].str.replace("_24V","", regex=False), rotation=45, ha="right", fontsize=7)
    ax5.set_ylim(0, 1.05)
    ax5.set_title("Axis fractions of 1× energy")
    ax5.set_ylabel("fraction")
    ax5.legend()

    ax6 = fig.add_subplot(gs[1,2])
    for cond, sub in df.groupby("condition"):
        ax6.scatter([cond]*len(sub), sub["P"], color=colors.get(cond), s=70)
    ax6.axhline(CFG.P_threshold, linestyle="--", label="P reference")
    ax6.set_title("Temporal persistence of p1")
    ax6.set_ylabel("P")
    ax6.set_ylim(0, 1.05)
    ax6.grid(True, axis="y", alpha=0.3)
    ax6.legend()

    fig.suptitle("Vector 1× Energy + Directional Redistribution Diagnostic", fontsize=14, fontweight="bold")
    fig.savefig(CFG.out_summary_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_realtime(all_windows: List[WindowMetrics]):
    df = pd.DataFrame([w.__dict__ for w in all_windows])
    trials = df["trial"].unique()

    fig, axes = plt.subplots(len(trials), 1, figsize=(12, 3 * len(trials)), sharex=False)
    if len(trials) == 1:
        axes = [axes]

    for ax, trial in zip(axes, trials):
        sub = df[df["trial"] == trial]
        ax.plot(sub["window_idx"], sub["p1"], marker="o", label="p1")
        ax2 = ax.twinx()
        ax2.plot(sub["window_idx"], sub["S"], marker="x", linestyle="--", label="S", alpha=0.7)

        ax.set_title(f"{sub['condition'].iloc[0]} / {trial}")
        ax.set_xlabel("window")
        ax.set_ylabel("p1")
        ax2.set_ylabel("S")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Window-Level Concentration and Severity")
    fig.tight_layout()
    fig.savefig(CFG.out_realtime_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

# Main
def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    log.info("Building healthy baseline from %s", CFG.baseline_condition)
    w0_data = load_condition(CFG.baseline_condition)
    baseline = build_baseline(w0_data)

    all_windows: List[WindowMetrics] = []
    summaries: List[TrialSummary] = []

    for condition in CFG.conditions:
        log.info("Analysing condition: %s", condition)
        data = load_condition(condition)

        for trial, t, fs, x, y, z in data:
            baseline_arg = None if condition == CFG.baseline_condition else baseline
            windows = analyse_trial(condition, trial, t, fs, x, y, z, baseline_arg)

            if not windows:
                continue

            # For W0 trial summaries, compute baseline-relative DR manually for interpretability.
            if condition == CFG.baseline_condition:
                for w in windows:
                    current = np.array([w.fx, w.fy, w.fz])
                    w.DR = float(np.sum(np.abs(current - baseline.median_axis_frac)))
                    w.Rv = w.E1_vector / baseline.median_E1_vector
                    w.S = np.log10(w.Rv) if w.Rv > 0 else np.nan

            all_windows.extend(windows)
            summary = summarize_trial(condition, trial, windows, baseline)
            summaries.append(summary)

            print("\n" + "─" * 78)
            print(f"{condition} / {trial}")
            print(summary.diagnosis)
            print(summary.severity_statement)
            print(summary.explanation)
            print("─" * 78)

    write_window_csv(all_windows)
    write_trial_csv(summaries)
    plot_summary(summaries, baseline)
    plot_realtime(all_windows)

    log.info("Wrote %s", CFG.out_trial_csv)
    log.info("Wrote %s", CFG.out_window_csv)
    log.info("Wrote %s", CFG.out_summary_png)
    log.info("Wrote %s", CFG.out_realtime_png)


if __name__ == "__main__":
    main()
