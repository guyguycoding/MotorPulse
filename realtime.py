"""
vector_rdp_realtime.py
───────────────────────────────────────────────────────────────────────────────
Real-time motor imbalance diagnostic using PhyPhox HTTP API.

Same physics as vector_rdp_diagnostic.py — Hann-windowed FFT, vector 1×
energy, S = log10(Rv), p1 concentration, DR directional redistribution,
persistence P, and the same 3-evidence diagnosis logic.

Requirements:
    pip install rich requests numpy scipy

Usage:
    1. Open PhyPhox on your phone.
    2. Start the "Acceleration (without g)" experiment and press play.
    3. Tap the three-dot menu → Allow Remote Access.
       Note the IP address shown (e.g. 192.168.1.42).
    4. Run:
           python vector_rdp_realtime.py --ip 192.168.1.42

    The script first collects a healthy baseline (W0), then switches to
    live monitoring automatically.

Optional flags:
    --port      PhyPhox remote port (default 8080)
    --baseline-windows  Number of windows for baseline (default 20)
    --window-samples    Samples per analysis window (default 256)
    --poll-hz   How many times per second to poll PhyPhox (default 8)
"""

from __future__ import annotations

import argparse
import sys
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np
import requests
from numpy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text
from rich import box


# ─── Config ───────────────────────────────────────────────────────────────────

@dataclass
class Config:
    ip: str = "192.168.1.1"
    port: int = 8080
    baseline_target: int = 20
    window_samples: int = 256
    window_overlap: float = 0.5
    poll_hz: float = 8.0
    f1_search_band: Tuple[float, float] = (5.0, 40.0)
    harmonic_bw_fraction: float = 0.10
    analysis_max_harmonic: float = 4.0
    robust_k: float = 3.0
    p_threshold: float = 0.70
    history_len: int = 60          # windows kept for trend display
    recent_median_len: int = 5     # windows averaged for live display


CFG = Config()


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class Baseline:
    med_E1v: float
    med_p1: float
    med_axis_frac: np.ndarray
    med_DR: float
    med_f1: float
    R_threshold: float
    p1_threshold: float
    DR_threshold: float


@dataclass
class WindowMetrics:
    f1: float
    E1v: float
    p1: float
    fx: float
    fy: float
    fz: float
    DR: float
    Rv: float
    S: float


@dataclass
class AppState:
    phase: str = "connect"          # connect | baseline | monitor
    connected: bool = False
    fs: float = 100.0

    # raw sample ring buffer
    buf_x: Deque[float] = field(default_factory=lambda: deque(maxlen=4096))
    buf_y: Deque[float] = field(default_factory=lambda: deque(maxlen=4096))
    buf_z: Deque[float] = field(default_factory=lambda: deque(maxlen=4096))
    last_ts: float = 0.0

    # baseline collection
    bl_windows: List[WindowMetrics] = field(default_factory=list)
    baseline: Optional[Baseline] = None

    # monitoring history
    history: Deque[WindowMetrics] = field(default_factory=lambda: deque(maxlen=200))

    # UI state
    status_msg: str = "Starting…"
    log_lines: Deque[str] = field(default_factory=lambda: deque(maxlen=8))

    # latest computed values for display
    live: Optional[WindowMetrics] = None
    diagnosis: str = "—"
    diag_level: str = "dim"         # dim | green | yellow | red


# ─── DSP ──────────────────────────────────────────────────────────────────────

def fft_power(signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(signal)
    win = hann(n)
    freqs = rfftfreq(n, 1.0 / fs)
    power = np.abs(rfft(signal * win)) ** 2 / np.sum(win ** 2)
    return freqs, power


def parabolic_peak(freqs: np.ndarray, power: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(power) - 1:
        return float(freqs[idx])
    a, b, g = power[idx - 1], power[idx], power[idx + 1]
    denom = a - 2 * b + g
    if abs(denom) < 1e-20:
        return float(freqs[idx])
    offset = 0.5 * (a - g) / denom
    return float(freqs[idx] + offset * (freqs[1] - freqs[0]))


def detect_f1(x: np.ndarray, y: np.ndarray, z: np.ndarray, fs: float) -> float:
    fx, px = fft_power(x, fs)
    _, py = fft_power(y, fs)
    _, pz = fft_power(z, fs)
    pvec = px + py + pz
    lo, hi = CFG.f1_search_band
    hi = min(hi, fs / 2)
    mask = (fx >= lo) & (fx <= hi)
    if not mask.any():
        raise ValueError("f1 search band is empty")
    local_idx = int(np.argmax(pvec[mask]))
    global_idx = int(np.where(mask)[0][local_idx])
    return parabolic_peak(fx, pvec, global_idx)


def band_energy(freqs: np.ndarray, power: np.ndarray, center: float, bw: float) -> float:
    mask = (freqs >= center - bw) & (freqs <= center + bw)
    return float(np.sum(power[mask])) if mask.any() else 0.0


def compute_window(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    fs: float, f1: float,
    baseline: Optional[Baseline],
) -> WindowMetrics:
    freqs, px = fft_power(x, fs)
    _, py = fft_power(y, fs)
    _, pz = fft_power(z, fs)
    pvec = px + py + pz

    bw = CFG.harmonic_bw_fraction * f1
    E1X = band_energy(freqs, px, f1, bw)
    E1Y = band_energy(freqs, py, f1, bw)
    E1Z = band_energy(freqs, pz, f1, bw)
    E1v = E1X + E1Y + E1Z

    hi = min(CFG.analysis_max_harmonic * f1, fs / 2)
    mask = (freqs >= CFG.f1_search_band[0]) & (freqs <= hi)
    total = float(np.sum(pvec[mask])) if mask.any() else 0.0
    p1 = E1v / total if total > 1e-30 else np.nan

    if E1v > 1e-30:
        fx, fy, fz = E1X / E1v, E1Y / E1v, E1Z / E1v
    else:
        fx = fy = fz = np.nan

    DR = Rv = S = np.nan
    if baseline is not None and np.all(np.isfinite([fx, fy, fz])):
        DR = float(np.sum(np.abs(np.array([fx, fy, fz]) - baseline.med_axis_frac)))
        if baseline.med_E1v > 1e-30:
            Rv = E1v / baseline.med_E1v
            S = float(np.log10(Rv)) if Rv > 0 else np.nan

    return WindowMetrics(f1=f1, E1v=E1v, p1=p1, fx=fx, fy=fy, fz=fz, DR=DR, Rv=Rv, S=S)


def robust_median(vals: List[float]) -> float:
    arr = np.array([v for v in vals if np.isfinite(v)])
    return float(np.median(arr)) if len(arr) else np.nan


def iqr_val(vals: List[float]) -> float:
    arr = np.array([v for v in vals if np.isfinite(v)])
    if len(arr) < 2:
        return np.nan
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def build_baseline(windows: List[WindowMetrics]) -> Baseline:
    E1v = [w.E1v for w in windows]
    p1s = [w.p1 for w in windows]
    fxs = [w.fx for w in windows]
    fys = [w.fy for w in windows]
    fzs = [w.fz for w in windows]
    f1s = [w.f1 for w in windows]

    med_E1v = robust_median(E1v)
    iqr_E1v = iqr_val(E1v)
    med_p1 = robust_median(p1s)
    iqr_p1 = iqr_val(p1s)
    med_frac = np.array([robust_median(fxs), robust_median(fys), robust_median(fzs)])

    fracs = np.array([[w.fx, w.fy, w.fz] for w in windows])
    dr_arr = np.sum(np.abs(fracs - med_frac), axis=1)
    med_DR = float(np.median(dr_arr))
    iqr_DR = float(np.percentile(dr_arr, 75) - np.percentile(dr_arr, 25))

    R_iqr = iqr_E1v / med_E1v if med_E1v > 1e-30 else np.nan

    return Baseline(
        med_E1v=med_E1v,
        med_p1=med_p1,
        med_axis_frac=med_frac,
        med_DR=med_DR,
        med_f1=robust_median(f1s),
        R_threshold=float(1 + CFG.robust_k * R_iqr),
        p1_threshold=float(med_p1 + CFG.robust_k * iqr_p1),
        DR_threshold=float(med_DR + CFG.robust_k * iqr_DR),
    )


def run_diagnosis(
    recent: List[WindowMetrics],
    history: Deque[WindowMetrics],
    baseline: Baseline,
) -> Tuple[str, str]:
    """Returns (diagnosis_text, level) where level in dim|green|yellow|red."""
    med_Rv = robust_median([w.Rv for w in recent])
    med_S  = robust_median([w.S  for w in recent])
    med_p1 = robust_median([w.p1 for w in recent])
    med_DR = robust_median([w.DR for w in recent])

    p1_vals = [w.p1 for w in list(history)[-20:] if np.isfinite(w.p1)]
    P = np.nan
    if len(p1_vals) >= 2:
        med_p1h = np.median(p1_vals)
        P = 1 - (iqr_val(p1_vals) / med_p1h) if med_p1h > 1e-12 else np.nan

    growth      = np.isfinite(med_Rv) and med_Rv >= baseline.R_threshold
    conc        = np.isfinite(med_p1) and med_p1 >= baseline.p1_threshold
    redist      = np.isfinite(med_DR) and med_DR >= baseline.DR_threshold
    stable      = np.isfinite(P) and P >= CFG.p_threshold

    if not growth:
        return (
            f"No evidence of imbalance  (Rv={med_Rv:.2f}, within baseline range)",
            "green",
        )

    ev, notes = 0, []
    if conc:   ev += 1; notes.append("high 1× conc")
    if redist: ev += 1; notes.append("axis redistribution")
    if stable: ev += 1; notes.append("stable persistence")

    strong = ev >= 2
    parts = ["Evidence supports imbalance" if strong else "Possible imbalance (weak evidence)"]
    if redist: parts.append("+ directional redistribution")
    if not stable: parts.append("+ temporal variability")
    parts.append(f"  Evidence {ev}/3: {', '.join(notes) if notes else 'none'}")
    parts.append(f"  S={med_S:.2f}  Rv={med_Rv:.1f}×  DR={med_DR:.3f}")

    return ("\n".join(parts), "red" if strong else "yellow")


# ─── PhyPhox HTTP ─────────────────────────────────────────────────────────────

BUF_TIME = "acc_time"
BUF_X    = "accX"
BUF_Y    = "accY"
BUF_Z    = "accZ"


def phy_url(path: str) -> str:
    return f"http://{CFG.ip}:{CFG.port}{path}"


def phy_get(path: str, timeout: float = 5.0):
    r = requests.get(phy_url(path), timeout=timeout)
    r.raise_for_status()
    return r.json()


def phy_control(cmd: str):
    """Send a control command (start / stop / clear) to PhyPhox."""
    r = requests.get(phy_url(f"/control?cmd={cmd}"), timeout=5.0)
    r.raise_for_status()
    return r.json()


def test_connection() -> bool:
    """
    Check connection, print experiment title and buffer names.
    Warns if expected buffer names are missing (user may need to update BUF_* constants).
    """
    try:
        cfg  = phy_get("/config")
        title   = cfg.get("title", "unknown experiment")
        buffers = [b["name"] for b in cfg.get("buffers", [])]
        print(f"Connected to PhyPhox  —  experiment: '{title}'")
        print(f"Available buffers: {buffers}")
        missing = [b for b in [BUF_TIME, BUF_X, BUF_Y, BUF_Z] if b not in buffers]
        if missing:
            print(
                f"\nWARNING: expected buffers {missing} not found in this experiment.\n"
                f"Update BUF_TIME / BUF_X / BUF_Y / BUF_Z at the top of the file.\n"
            )
        return True
    except Exception:
        return False


def fetch_samples(state: AppState) -> bool:
    """
    Pull only NEW accelerometer samples using incremental time-threshold fetching.
    Passes last_ts back to PhyPhox so each request returns only samples after
    that timestamp — identical approach to the working reference script.
    Returns True if new samples were appended.
    """
    t = state.last_ts  # 0.0 on first call → fetches everything

    # Build URL with time-threshold filter on X, Y, Z (same pattern as reference)
    url = (
        f"/get?"
        f"{BUF_TIME}={t}&"
        f"{BUF_X}={t}%7C{BUF_TIME}&"
        f"{BUF_Y}={t}%7C{BUF_TIME}&"
        f"{BUF_Z}={t}%7C{BUF_TIME}"
    )

    try:
        data = phy_get(url)
    except Exception as e:
        state.status_msg = f"Poll error: {e}"
        return False

    buf = data.get("buffer", {})
    ts  = buf.get(BUF_TIME, {}).get("buffer", [])
    xs  = buf.get(BUF_X,    {}).get("buffer", [])
    ys  = buf.get(BUF_Y,    {}).get("buffer", [])
    zs  = buf.get(BUF_Z,    {}).get("buffer", [])

    if not ts:
        return False

    # Update the time cursor so next poll only fetches newer samples
    state.last_ts = ts[-1]

    # Estimate sample rate from returned timestamps
    if len(ts) > 10:
        dt = (ts[-1] - ts[0]) / (len(ts) - 1)
        if dt > 0:
            state.fs = 1.0 / dt

    xs = np.array(xs); ys = np.array(ys); zs = np.array(zs)
    for i in range(len(xs)):
        state.buf_x.append(xs[i])
        state.buf_y.append(ys[i])
        state.buf_z.append(zs[i])

    return True


# ─── Rich UI ──────────────────────────────────────────────────────────────────

def fmt(v, decimals: int = 3, fallback: str = "—") -> str:
    if v is None or not np.isfinite(v):
        return fallback
    return f"{v:.{decimals}f}"


def spark(values: List[float], width: int = 30) -> str:
    """ASCII sparkline from a list of floats."""
    blocks = " ▁▂▃▄▅▆▇█"
    valid = [v for v in values if np.isfinite(v)]
    if len(valid) < 2:
        return "—" * width
    lo, hi = min(valid), max(valid)
    span = hi - lo or 1e-9
    chars = []
    for v in valid[-width:]:
        idx = int((v - lo) / span * (len(blocks) - 1))
        chars.append(blocks[max(0, min(len(blocks) - 1, idx))])
    return "".join(chars).ljust(width)


def make_layout(state: AppState) -> Layout:
    bl = state.baseline
    hist = list(state.history)
    recent = hist[-CFG.recent_median_len:] if hist else []
    live = state.live

    # ── Header panel ────────────────────────────────────────────────────────
    phase_colors = {"connect": "dim", "baseline": "cyan", "monitor": "green"}
    phase_names  = {"connect": "Connecting", "baseline": "Collecting baseline", "monitor": "Monitoring"}
    phase_col  = phase_colors.get(state.phase, "dim")
    phase_name = phase_names.get(state.phase, state.phase)

    header_text = Text()
    header_text.append("Motor Imbalance Diagnostic", style="bold")
    header_text.append(f"  ·  {CFG.ip}:{CFG.port}  ·  ", style="dim")
    header_text.append(f"[ {phase_name} ]", style=f"bold {phase_col}")
    header = Panel(header_text, style="bold", padding=(0, 1))

    # ── Status / log ────────────────────────────────────────────────────────
    log_text = Text()
    for line in state.log_lines:
        log_text.append(line + "\n", style="dim")
    log_text.append(state.status_msg, style="yellow")
    log_panel = Panel(log_text, title="Status", border_style="dim", padding=(0, 1))

    # ── Baseline panel ───────────────────────────────────────────────────────
    if state.phase == "baseline":
        n = len(state.bl_windows)
        t = CFG.baseline_target
        progress = Progress(
            TextColumn("[cyan]{task.description}"),
            BarColumn(bar_width=30),
            TextColumn("{task.completed}/{task.total}"),
        )
        task = progress.add_task("Baseline windows", total=t, completed=n)
        bl_panel = Panel(progress, title="Baseline collection", border_style="cyan", padding=(0, 1))
    elif bl is not None:
        t = Table(box=None, show_header=False, padding=(0, 1))
        t.add_column(style="dim", width=22)
        t.add_column(style="bold")
        t.add_row("f1 (baseline)",       f"{fmt(bl.med_f1, 2)} Hz")
        t.add_row("E1v (baseline)",      f"{bl.med_E1v:.4g}")
        t.add_row("p1 (baseline)",       fmt(bl.med_p1))
        t.add_row("Axis frac X/Y/Z",
                  f"{fmt(bl.med_axis_frac[0])} / {fmt(bl.med_axis_frac[1])} / {fmt(bl.med_axis_frac[2])}")
        t.add_row("R threshold (≥imb)",  fmt(bl.R_threshold, 3))
        t.add_row("p1 threshold",        fmt(bl.p1_threshold))
        t.add_row("DR threshold",        fmt(bl.DR_threshold))
        bl_panel = Panel(t, title="Baseline (W0)", border_style="dim", padding=(0, 1))
    else:
        bl_panel = Panel(
            Text("No baseline yet. Press Enter to start collection.", style="dim"),
            title="Baseline (W0)", border_style="dim", padding=(0, 1),
        )

    # ── Live metrics panel ───────────────────────────────────────────────────
    if live is not None:
        med_S  = robust_median([w.S  for w in recent])
        med_Rv = robust_median([w.Rv for w in recent])
        med_p1 = robust_median([w.p1 for w in recent])
        med_DR = robust_median([w.DR for w in recent])

        def s_color(s):
            if not np.isfinite(s): return "dim"
            if s < 0.3: return "green"
            if s < 1.0: return "yellow"
            if s < 2.0: return "red"
            return "bold red"

        mt = Table(box=None, show_header=False, padding=(0, 1))
        mt.add_column(style="dim", width=22)
        mt.add_column()

        mt.add_row("f1 detected",
                   Text(f"{fmt(live.f1, 2)} Hz", style="bold"))
        mt.add_row("S = log10(Rv)",
                   Text(fmt(med_S, 3), style=s_color(med_S) + " bold"))
        mt.add_row("Rv (× baseline)",
                   Text(fmt(med_Rv, 2) + "×", style=s_color(med_S)))
        mt.add_row("p1 (1× concentration)",
                   Text(fmt(med_p1, 3), style="bold"))
        mt.add_row("DR (axis shift)",
                   Text(fmt(med_DR, 3), style="bold"))

        # axis fraction bar
        fx, fy, fz = live.fx, live.fy, live.fz
        if all(np.isfinite(v) for v in [fx, fy, fz]):
            bar_w = 28
            xw = int(fx * bar_w)
            yw = int(fy * bar_w)
            zw = bar_w - xw - yw
            axis_bar = Text()
            axis_bar.append("X " + "█" * xw, style="cyan")
            axis_bar.append("Y " + "█" * yw, style="green")
            axis_bar.append("Z " + "█" * max(0, zw), style="magenta")
            mt.add_row("Axis 1× fractions", axis_bar)
        else:
            mt.add_row("Axis 1× fractions", Text("—", style="dim"))

        live_panel = Panel(mt, title=f"Live metrics  (median of last {CFG.recent_median_len} windows)", border_style="green", padding=(0, 1))
    else:
        live_panel = Panel(
            Text("Waiting for data…", style="dim"),
            title="Live metrics", border_style="dim", padding=(0, 1),
        )

    # ── Sparkline trend panel ────────────────────────────────────────────────
    S_vals  = [w.S  for w in hist]
    p1_vals = [w.p1 for w in hist]
    spark_text = Text()
    spark_text.append("S   ", style="dim")
    spark_text.append(spark(S_vals,  40), style="yellow")
    spark_text.append(f"  {fmt(robust_median(S_vals[-10:]), 3)}\n", style="dim")
    spark_text.append("p1  ", style="dim")
    spark_text.append(spark(p1_vals, 40), style="cyan")
    spark_text.append(f"  {fmt(robust_median(p1_vals[-10:]), 3)}", style="dim")
    trend_panel = Panel(spark_text, title=f"Trend  ({len(hist)} windows)", border_style="dim", padding=(0, 1))

    # ── Diagnosis panel ──────────────────────────────────────────────────────
    level_styles = {"dim": "dim", "green": "bold green", "yellow": "bold yellow", "red": "bold red"}
    diag_panel = Panel(
        Text(state.diagnosis, style=level_styles.get(state.diag_level, "dim")),
        title="Diagnosis",
        border_style=state.diag_level if state.diag_level != "dim" else "dim",
        padding=(0, 1),
    )

    # ── Assemble layout ─────────────────────────────────────────────────────
    layout = Layout()
    layout.split_column(
        Layout(header,      name="header",    size=3),
        Layout(name="main", ratio=1),
        Layout(log_panel,   name="log",       size=5),
    )
    layout["main"].split_row(
        Layout(name="left",  ratio=1),
        Layout(name="right", ratio=1),
    )
    layout["left"].split_column(
        Layout(bl_panel,   name="baseline", ratio=1),
        Layout(live_panel, name="live",     ratio=2),
    )
    layout["right"].split_column(
        Layout(trend_panel, name="trend",   ratio=1),
        Layout(diag_panel,  name="diag",    ratio=1),
    )
    return layout


# ─── Main loop ────────────────────────────────────────────────────────────────

def log(state: AppState, msg: str):
    ts = time.strftime("%H:%M:%S")
    state.log_lines.append(f"[{ts}] {msg}")


def poll_loop(state: AppState, stop_event: threading.Event):
    """Background thread: poll PhyPhox and update state."""
    N = CFG.window_samples
    hop = int(N * (1 - CFG.window_overlap))
    interval = 1.0 / CFG.poll_hz

    while not stop_event.is_set():
        t0 = time.time()

        if state.phase in ("baseline", "monitor"):
            new = fetch_samples(state)

            if new and len(state.buf_x) >= N:
                # Extract latest window
                arr_x = np.array(list(state.buf_x)[-N:])
                arr_y = np.array(list(state.buf_y)[-N:])
                arr_z = np.array(list(state.buf_z)[-N:])

                # DC remove
                arr_x -= arr_x.mean()
                arr_y -= arr_y.mean()
                arr_z -= arr_z.mean()

                try:
                    f1 = detect_f1(arr_x, arr_y, arr_z, state.fs)
                except Exception as e:
                    state.status_msg = f"f1 detection failed: {e}"
                    time.sleep(interval)
                    continue

                bl = state.baseline if state.phase == "monitor" else None
                m = compute_window(arr_x, arr_y, arr_z, state.fs, f1, bl)
                state.live = m

                if state.phase == "baseline":
                    state.bl_windows.append(m)
                    n = len(state.bl_windows)
                    state.status_msg = f"Baseline: {n}/{CFG.baseline_target} windows  |  fs≈{state.fs:.0f} Hz  |  f1≈{f1:.2f} Hz"
                    if n >= CFG.baseline_target:
                        state.baseline = build_baseline(state.bl_windows)
                        bl = state.baseline
                        log(state, f"Baseline built — f1={bl.med_f1:.2f} Hz  E1v={bl.med_E1v:.4g}  R_thr={bl.R_threshold:.2f}  DR_thr={bl.DR_threshold:.3f}")
                        state.phase = "monitor"
                        state.buf_x.clear(); state.buf_y.clear(); state.buf_z.clear()
                        state.last_ts = 0.0   # restart incremental fetch from current time

                elif state.phase == "monitor":
                    state.history.append(m)
                    hist = list(state.history)
                    recent = hist[-CFG.recent_median_len:]
                    diag, level = run_diagnosis(recent, state.history, state.baseline)
                    state.diagnosis = diag
                    state.diag_level = level
                    state.status_msg = (
                        f"Window #{len(hist)}  |  fs≈{state.fs:.0f} Hz  |  f1≈{f1:.2f} Hz  |  "
                        f"S={fmt(m.S, 3)}  p1={fmt(m.p1, 3)}  DR={fmt(m.DR, 3)}"
                    )
            else:
                if state.phase in ("baseline", "monitor"):
                    state.status_msg = f"Buffering… {len(state.buf_x)}/{N} samples"

        elapsed = time.time() - t0
        time.sleep(max(0, interval - elapsed))


def main():
    parser = argparse.ArgumentParser(description="Real-time PhyPhox motor imbalance diagnostic")
    parser.add_argument("--ip",                required=True,      help="PhyPhox device IP address")
    parser.add_argument("--port",              type=int, default=8080)
    parser.add_argument("--baseline-windows",  type=int, default=20,  dest="baseline_windows")
    parser.add_argument("--window-samples",    type=int, default=256, dest="window_samples")
    parser.add_argument("--poll-hz",           type=float, default=8.0, dest="poll_hz")
    args = parser.parse_args()

    CFG.ip               = args.ip
    CFG.port             = args.port
    CFG.baseline_target  = args.baseline_windows
    CFG.window_samples   = args.window_samples
    CFG.poll_hz          = args.poll_hz

    console = Console()
    state = AppState()

    # ── Connection test ──────────────────────────────────────────────────────
    console.print(f"\n[bold]Vector RDP — Real-time Diagnostic[/bold]  ({CFG.ip}:{CFG.port})\n")
    console.print("Testing PhyPhox connection…", end=" ")
    if not test_connection():
        console.print("[red]FAILED[/red]")
        console.print(
            "\nCould not reach PhyPhox. Check:\n"
            "  1. Phone and computer are on the same WiFi\n"
            "  2. PhyPhox → three-dot menu → Allow Remote Access is ON\n"
            "  3. The accelerometer experiment is running (play pressed)\n"
            f"  4. IP is correct: {CFG.ip}\n"
        )
        sys.exit(1)
    console.print("[green]OK[/green]")

    # Clear old data and (re)start measurement — same as working reference script
    console.print("Clearing PhyPhox buffers…", end=" ")
    phy_control("clear")
    console.print("[green]done[/green]")

    console.print("Starting PhyPhox measurement…", end=" ")
    try:
        result = phy_control("start")
        if not result.get("result", False):
            raise RuntimeError("PhyPhox returned result=false for start command")
        console.print("[green]done[/green]")
    except Exception as e:
        console.print(f"[yellow]warning: {e}[/yellow]  (experiment may already be running)")

    state.connected = True
    state.phase = "baseline"
    state.last_ts = 0.0          # incremental fetch starts from t=0
    state.status_msg = "Starting baseline collection…"
    log(state, f"Connected to PhyPhox at {CFG.ip}:{CFG.port}")
    log(state, f"Collecting {CFG.baseline_target} baseline windows (run motor healthy now).")

    # ── Background poll thread ───────────────────────────────────────────────
    stop_event = threading.Event()
    poll_thread = threading.Thread(target=poll_loop, args=(state, stop_event), daemon=True)
    poll_thread.start()

    # ── Rich live display ────────────────────────────────────────────────────
    try:
        with Live(make_layout(state), console=console, refresh_per_second=4, screen=True) as live:
            while True:
                live.update(make_layout(state))
                time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        try:
            phy_control("stop")
        except Exception:
            pass
        console.print("\n[dim]Stopped.[/dim]")


if __name__ == "__main__":
    main()