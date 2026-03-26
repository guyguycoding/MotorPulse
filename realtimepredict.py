"""
realtime_predict.py  —  Live imbalance detection via phyphox REST API
======================================================================

SETUP
-----
1. Open phyphox on your phone → open the "Acceleration (without g)" experiment
2. Tap the menu → "Allow remote access"
3. Note the IP address shown, e.g.  http://10.0.0.24  (iOS omits the port)
4. Make sure your PC and phone are on the same Wi-Fi network
5. Train your model first (run ml_imbalance_classifier.py) so that
   rf_imbalance_model.joblib and rf_imbalance_feature_cols.joblib exist

USAGE
-----
    python realtime_predict.py --host 10.0.0.24 --port 80     # iOS
    python realtime_predict.py --host 192.168.1.5             # Android (default 8080)

INSTALL DEPS (if needed)
------------------------
    pip install requests scipy numpy scikit-learn joblib matplotlib

FEATURES
--------
* Live scrolling magnitude plot with colour-coded prediction background
* Per-class probability bar chart updated every window
* Imbalance alert: audible beep + bright red banner after N consecutive
  imbalanced (non-W0) smoothed predictions
* Majority-vote smoother over recent windows to reduce flicker
"""

import time
import argparse
import threading
import sys
from collections import deque

import numpy as np
import requests
import joblib
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation
from matplotlib.patches import FancyBboxPatch
from scipy.fft import rfft, rfftfreq

#  Must match your training config exactly 
WINDOW_SIZE              = 200
FS                       = 100.0
EXPECTED_ROT_FREQ_HZ     = 11.5
ROT_FREQ_BAND_HALF_WIDTH = 1.0
MODEL_FILE               = "rf_imbalance_model.joblib"
FEATURE_COLS_FILE        = "rf_imbalance_feature_cols.joblib"

#  phyphox buffer names (confirmed from /config on iOS) 
BUF_TIME = "acc_time"
BUF_X    = "accX"
BUF_Y    = "accY"
BUF_Z    = "accZ"

#  Polling & smoothing 
POLL_INTERVAL_S  = 0.2   # how often to query phyphox (seconds)
VOTE_HISTORY     = 5     # majority-vote over this many recent predictions

#  Alert settings 
IMBALANCE_LABELS        = {"W7", "W11"}   # labels that count as imbalanced
ALERT_CONSECUTIVE       = 4              # smoothed imbalance predictions in a
                                         # row before alert fires
ALERT_COOLDOWN_S        = 5.0            # seconds before alert can fire again

#  Plot settings ─
PLOT_HISTORY_SAMPLES    = 500            # how many magnitude samples to show
PLOT_REFRESH_INTERVAL   = 200            # matplotlib animation interval (ms)

# Colour per label — used for background shading and bar chart
LABEL_COLORS = {
    "W0":  "#2ecc71",   # green  — balanced
    "W7":  "#e67e22",   # orange — mild imbalance
    "W11": "#e74c3c",   # red    — severe imbalance
}
ALERT_COLOR  = "#e74c3c"
NORMAL_COLOR = "#2ecc71"
# 


#  Feature extraction (mirrors ml_imbalance_classifier.py exactly) 

def extract_time_features(signal: np.ndarray) -> dict:
    return {
        "rms":          float(np.sqrt(np.mean(signal ** 2))),
        "std":          float(np.std(signal)),
        "peak_to_peak": float(np.max(signal) - np.min(signal)),
        "mean_abs":     float(np.mean(np.abs(signal))),
        "max_abs":      float(np.max(np.abs(signal))),
    }


def extract_frequency_features(signal: np.ndarray, fs: float) -> dict:
    centered = signal - np.mean(signal)
    n = len(centered)
    yf = np.abs(rfft(centered))
    xf = rfftfreq(n, d=1.0 / fs)

    nonzero_mask = xf > 0
    xf_nz = xf[nonzero_mask]
    yf_nz = yf[nonzero_mask]

    if len(xf_nz) == 0:
        return dict(dominant_freq=0., dominant_amp=0.,
                    rot_band_peak_freq=0., rot_band_peak_amp=0.,
                    spectral_energy=0.)

    idx = np.argmax(yf_nz)

    band_mask = (
        (xf >= EXPECTED_ROT_FREQ_HZ - ROT_FREQ_BAND_HALF_WIDTH) &
        (xf <= EXPECTED_ROT_FREQ_HZ + ROT_FREQ_BAND_HALF_WIDTH)
    )
    if np.any(band_mask):
        bx, by = xf[band_mask], yf[band_mask]
        bi = np.argmax(by)
        rot_freq, rot_amp = float(bx[bi]), float(by[bi])
    else:
        rot_freq = rot_amp = 0.0

    return {
        "dominant_freq":      float(xf_nz[idx]),
        "dominant_amp":       float(yf_nz[idx]),
        "rot_band_peak_freq": rot_freq,
        "rot_band_peak_amp":  rot_amp,
        "spectral_energy":    float(np.sum(yf_nz ** 2)),
    }


def extract_features_as_row(signal: np.ndarray, feature_cols: list) -> np.ndarray:
    feats = {}
    feats.update(extract_time_features(signal))
    feats.update(extract_frequency_features(signal, FS))
    return np.array([feats[col] for col in feature_cols], dtype=np.float64)


#  Phyphox REST client 

class PhyphoxStreamer:
    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.base      = f"http://{host}:{port}"
        self.timeout   = timeout
        self.last_time = 0.0

    def start(self):
        r = requests.get(f"{self.base}/control?cmd=start", timeout=self.timeout)
        r.raise_for_status()
        if not r.json().get("result", False):
            raise RuntimeError("phyphox returned result=false for start command")
        print("phyphox measurement started")

    def stop(self):
        try:
            requests.get(f"{self.base}/control?cmd=stop", timeout=self.timeout)
            print("\nphyphox measurement stopped")
        except Exception:
            pass

    def clear(self):
        requests.get(f"{self.base}/control?cmd=clear", timeout=self.timeout)
        self.last_time = 0.0
        print("phyphox buffers cleared")

    def check_connection(self):
        resp = requests.get(f"{self.base}/config", timeout=self.timeout)
        resp.raise_for_status()
        cfg     = resp.json()
        title   = cfg.get("title", "unknown experiment")
        buffers = [b["name"] for b in cfg.get("buffers", [])]
        print(f"Connected to phyphox  --  experiment: '{title}'")
        print(f"Available buffers: {buffers}")
        missing = [b for b in [BUF_TIME, BUF_X, BUF_Y, BUF_Z] if b not in buffers]
        if missing:
            print(
                f"\nWARNING: expected buffers {missing} not found.\n"
                f"Update BUF_TIME / BUF_X / BUF_Y / BUF_Z at the top of this file.\n"
            )
        return buffers

    def fetch_new_samples(self) -> np.ndarray:
        """
        Fetch new X/Y/Z samples and return computed magnitude.
        Uses incremental time-threshold fetching for efficiency.
        """
        t   = self.last_time
        url = (
            f"{self.base}/get?"
            f"{BUF_TIME}={t}&"
            f"{BUF_X}={t}%7C{BUF_TIME}&"
            f"{BUF_Y}={t}%7C{BUF_TIME}&"
            f"{BUF_Z}={t}%7C{BUF_TIME}"
        )
        resp = requests.get(url, timeout=self.timeout)
        resp.raise_for_status()
        buf   = resp.json()["buffer"]
        t_arr = buf[BUF_TIME]["buffer"]
        ax    = buf[BUF_X]["buffer"]
        ay    = buf[BUF_Y]["buffer"]
        az    = buf[BUF_Z]["buffer"]
        if not t_arr:
            return np.array([])
        self.last_time = t_arr[-1]
        ax = np.array(ax)
        ay = np.array(ay)
        az = np.array(az)
        return np.sqrt(ax**2 + ay**2 + az**2)


#  Alert logic 

def _beep_sounddevice(freq=880, duration=0.3, volume=0.8, repeats=3):
    """Play a pure sine-wave tone using sounddevice (most reliable method)."""
    import sounddevice as sd
    sr = 44100
    t  = np.linspace(0, duration, int(sr * duration), endpoint=False)
    tone = (volume * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    for _ in range(repeats):
        sd.play(tone, samplerate=sr)
        sd.wait()
        time.sleep(0.08)


def _beep_winsound(freq=880, duration=300, repeats=3):
    import winsound
    for _ in range(repeats):
        winsound.Beep(freq, duration)
        time.sleep(0.08)


def play_alert_sound():
    """
    Play an audible alert tone.
    Tries sounddevice first (cross-platform, most reliable),
    falls back to winsound on Windows, then prints a terminal warning.

    Install sounddevice with:  pip install sounddevice
    """
    try:
        _beep_sounddevice()
        return
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            _beep_winsound()
            return
        except Exception:
            pass

    # Last resort: visible terminal alert
    print("\n*** ALERT: IMBALANCE DETECTED ***", flush=True)


class AlertManager:
    def __init__(self):
        self.consecutive_imbalance = 0
        self.last_alert_time       = 0.0
        self.alert_active          = False   # True while banner should show

    def update(self, smoothed_pred: str) -> bool:
        """
        Call once per prediction tick.
        Returns True if a new alert just fired this tick.
        """
        if smoothed_pred in IMBALANCE_LABELS:
            self.consecutive_imbalance += 1
        else:
            self.consecutive_imbalance = 0
            self.alert_active = False

        now = time.time()
        if (
            self.consecutive_imbalance >= ALERT_CONSECUTIVE
            and (now - self.last_alert_time) > ALERT_COOLDOWN_S
        ):
            self.last_alert_time = now
            self.alert_active    = True
            # Play sound in background so it doesn't block the plot
            threading.Thread(target=play_alert_sound, daemon=True).start()
            return True

        return False


#  Shared state between polling thread and plot 

class SharedState:
    def __init__(self, classes):
        self.lock             = threading.Lock()
        self.classes          = classes
        self.mag_history      = deque(maxlen=PLOT_HISTORY_SAMPLES)
        self.smoothed_pred    = "?"
        self.window_pred      = "?"
        self.probs            = [0.0] * len(classes)
        self.conf             = 0.0
        self.samples_total    = 0
        self.alert_active     = False
        self.ready            = False   # True once first window is full


#  Polling thread 

def polling_thread(streamer, model, feature_cols, state, alert_mgr, stop_event):
    rolling      = deque(maxlen=WINDOW_SIZE)
    pred_history = deque(maxlen=VOTE_HISTORY)
    classes      = state.classes

    while not stop_event.is_set():
        try:
            mag = streamer.fetch_new_samples()
        except Exception as e:
            print(f"\n[poll] fetch error: {e}")
            time.sleep(1.0)
            continue

        if mag.size > 0:
            rolling.extend(mag.tolist())
            with state.lock:
                state.mag_history.extend(mag.tolist())
                state.samples_total += mag.size

        if len(rolling) == WINDOW_SIZE:
            window   = np.array(rolling)
            feat_vec = extract_features_as_row(window, feature_cols)
            X        = feat_vec.reshape(1, -1)

            pred  = model.predict(X)[0]
            probs = model.predict_proba(X)[0].tolist()
            conf  = probs[classes.index(pred)] * 100

            pred_history.append(pred)
            votes = {}
            for p in pred_history:
                votes[p] = votes.get(p, 0) + 1
            smoothed = max(votes, key=votes.get)

            fired = alert_mgr.update(smoothed)

            with state.lock:
                state.window_pred  = pred
                state.smoothed_pred = smoothed
                state.probs        = probs
                state.conf         = conf
                state.alert_active = alert_mgr.alert_active
                state.ready        = True

            if fired:
                print(f"\n*** IMBALANCE ALERT: {smoothed} detected for "
                      f"{ALERT_CONSECUTIVE} consecutive windows! ***")

        time.sleep(POLL_INTERVAL_S)


#  Live plot ─

def run_plot(state, stop_event):
    fig = plt.figure(figsize=(13, 7))
    fig.patch.set_facecolor("#1a1a2e")

    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[3, 1],
        height_ratios=[3, 1],
        hspace=0.35,
        wspace=0.3,
    )

    ax_mag    = fig.add_subplot(gs[0, 0])   # scrolling magnitude signal
    ax_bar    = fig.add_subplot(gs[0, 1])   # probability bars
    ax_banner = fig.add_subplot(gs[1, :])   # status / alert banner

    for ax in [ax_mag, ax_bar, ax_banner]:
        ax.set_facecolor("#16213e")
        for spine in ax.spines.values():
            spine.set_color("#444466")

    #  magnitude plot setup 
    ax_mag.set_title("Live Acceleration Magnitude", color="white", fontsize=11, pad=8)
    ax_mag.set_xlabel("Samples (newest → right)", color="#aaaacc", fontsize=9)
    ax_mag.set_ylabel("|a|  (m/s²)", color="#aaaacc", fontsize=9)
    ax_mag.tick_params(colors="#aaaacc")

    mag_line, = ax_mag.plot([], [], color="#00d4ff", linewidth=0.9, alpha=0.9)
    bg_patch  = ax_mag.axvspan(0, 1, alpha=0.08, color=NORMAL_COLOR)  # prediction bg tint

    #  probability bar chart setup 
    classes = state.classes
    bar_colors = [LABEL_COLORS.get(c, "#8888aa") for c in classes]
    bars = ax_bar.bar(classes, [0] * len(classes), color=bar_colors, width=0.5, zorder=3)
    ax_bar.set_ylim(0, 1)
    ax_bar.set_title("Class Probabilities", color="white", fontsize=11, pad=8)
    ax_bar.set_ylabel("Probability", color="#aaaacc", fontsize=9)
    ax_bar.tick_params(colors="#aaaacc")
    ax_bar.set_facecolor("#16213e")
    ax_bar.yaxis.grid(True, color="#2a2a4a", zorder=0)
    ax_bar.set_axisbelow(True)
    prob_texts = [
        ax_bar.text(i, 0.02, "0%", ha="center", va="bottom",
                    color="white", fontsize=9, fontweight="bold", zorder=4)
        for i in range(len(classes))
    ]

    #  banner setup 
    ax_banner.set_xlim(0, 1)
    ax_banner.set_ylim(0, 1)
    ax_banner.axis("off")
    banner_bg = FancyBboxPatch(
        (0.01, 0.05), 0.98, 0.90,
        boxstyle="round,pad=0.02",
        linewidth=2,
        edgecolor=NORMAL_COLOR,
        facecolor="#0a2a0a",
        transform=ax_banner.transAxes,
        zorder=1,
    )
    ax_banner.add_patch(banner_bg)
    banner_text = ax_banner.text(
        0.5, 0.5, "Collecting data...",
        transform=ax_banner.transAxes,
        ha="center", va="center",
        fontsize=14, fontweight="bold",
        color="white", zorder=2,
    )

    plt.suptitle("Vibration Imbalance Detector", color="white",
                 fontsize=14, fontweight="bold", y=0.98)

    def update(_frame):
        with state.lock:
            mag_hist      = list(state.mag_history)
            smoothed      = state.smoothed_pred
            window_pred   = state.window_pred
            probs         = list(state.probs)
            conf          = state.conf
            samples_total = state.samples_total
            alert         = state.alert_active
            ready         = state.ready

        #  magnitude line 
        if mag_hist:
            y = np.array(mag_hist)
            x = np.arange(len(y))
            mag_line.set_data(x, y)
            ax_mag.set_xlim(0, max(len(y) - 1, 1))
            margin = max(0.5, (y.max() - y.min()) * 0.1) if len(y) > 1 else 0.5
            ax_mag.set_ylim(y.min() - margin, y.max() + margin)

            # tint background by current prediction
            pred_color = LABEL_COLORS.get(smoothed, "#888888") if ready else "#888888"
            bg_patch.set_facecolor(pred_color)
            bg_patch.set_bounds(0, ax_mag.get_ylim()[0],
                                max(len(y) - 1, 1),
                                ax_mag.get_ylim()[1] - ax_mag.get_ylim()[0])

        #  probability bars 
        for bar, prob, txt in zip(bars, probs, prob_texts):
            bar.set_height(prob)
            txt.set_text(f"{prob*100:.0f}%")
            txt.set_y(prob + 0.02)

        #  banner 
        if not ready:
            banner_text.set_text(f"Collecting data...  ({samples_total}/{WINDOW_SIZE} samples)")
            banner_bg.set_edgecolor("#888888")
            banner_bg.set_facecolor("#1a1a2e")
            banner_text.set_color("white")
        elif alert:
            banner_text.set_text(
                f"⚠  IMBALANCE DETECTED  —  {smoothed}  |  "
                f"confidence {conf:.1f}%  |  n={samples_total}"
            )
            banner_bg.set_edgecolor(ALERT_COLOR)
            banner_bg.set_facecolor("#3a0a0a")
            banner_text.set_color(ALERT_COLOR)
        else:
            pred_color = LABEL_COLORS.get(smoothed, "#888888")
            banner_text.set_text(
                f"Status: {smoothed}  "
                f"(window: {window_pred}, conf {conf:.1f}%)  |  "
                f"n={samples_total}"
            )
            banner_bg.set_edgecolor(pred_color)
            banner_bg.set_facecolor("#0a1a0a" if smoothed == "W0" else "#1a0a0a")
            banner_text.set_color(pred_color)

        return [mag_line, bg_patch, banner_text, banner_bg, *bars, *prob_texts]

    ani = matplotlib.animation.FuncAnimation(
        fig, update,
        interval=PLOT_REFRESH_INTERVAL,
        blit=False,
        cache_frame_data=False,
    )

    def on_close(_event):
        stop_event.set()

    fig.canvas.mpl_connect("close_event", on_close)
    plt.show()
    stop_event.set()   # also set if window is closed any other way


# Main 

def run_live(host: str, port: int):
    print(f"Loading model from '{MODEL_FILE}' ...")
    model        = joblib.load(MODEL_FILE)
    feature_cols = joblib.load(FEATURE_COLS_FILE)
    classes      = list(model.classes_)
    print(f"Classes:  {classes}")
    print(f"Features: {feature_cols}\n")

    streamer = PhyphoxStreamer(host, port)
    streamer.check_connection()
    streamer.clear()
    streamer.start()

    state     = SharedState(classes)
    alert_mgr = AlertManager()
    stop_event = threading.Event()

    # Polling runs in a background thread so the plot stays responsive
    t = threading.Thread(
        target=polling_thread,
        args=(streamer, model, feature_cols, state, alert_mgr, stop_event),
        daemon=True,
    )
    t.start()

    print(f"\nOpening live plot — close the window or press Ctrl+C to stop.\n")

    try:
        run_plot(state, stop_event)
    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl+C).")
    finally:
        stop_event.set()
        streamer.stop()


#  CLI 

def main():
    parser = argparse.ArgumentParser(
        description="Live imbalance detection with plot and alerts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--host", required=True,
        help="Phone IP shown in phyphox remote access (e.g. 10.0.0.24)"
    )
    parser.add_argument(
        "--port", type=int, default=8080,
        help="Port number (default: 8080 for Android; use 80 for iOS)"
    )
    args = parser.parse_args()
    run_live(args.host, args.port)


if __name__ == "__main__":
    main()