# inference.py
import os, json, io
import numpy as np
import joblib
import librosa
import matplotlib.pyplot as plt
import tensorflow as tf
import streamlit as st

# ----------------------------
# 1) Load frozen assets (cached for Streamlit)
# ----------------------------
@st.cache_resource
def load_assets(base_dir="."):
    """
    Cached loader (loads once per app boot, then reused).

    Expects (relative to repo root):
      models/cnn_bigru_segments.keras
      reports/final_demo_config.json
      reports/platt_topk0.10.joblib  (name depends on TOPK_FRAC in config)
    """
    reports_dir = os.path.join(base_dir, "reports")
    models_dir  = os.path.join(base_dir, "models")

    cfg_path = os.path.join(reports_dir, "final_demo_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing {cfg_path}")

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    topk_frac  = float(cfg["TOPK_FRAC"])
    platt_path = os.path.join(reports_dir, f"platt_topk{topk_frac:.2f}.joblib")
    model_path = os.path.join(models_dir, "cnn_bigru_segments.keras")

    if not os.path.exists(platt_path):
        raise FileNotFoundError(f"Missing {platt_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing {model_path}")

    platt = joblib.load(platt_path)
    model = tf.keras.models.load_model(model_path)

    return cfg, platt, model


# ----------------------------
# 2) Helpers
# ----------------------------
def sliding_window_indices(y, sr, win_sec, hop_sec):
    win = int(sr * win_sec)
    hop = int(sr * hop_sec)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    idx = []
    for start in range(0, len(y) - win + 1, hop):
        idx.append((start, start + win))
    return y, idx

def logmel_from_audio(w, sr, n_fft, hop_length, n_mels):
    S = librosa.feature.melspectrogram(
        y=w, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    return S_db.astype(np.float32)  # (n_mels, T)

def topk_mean(p, frac):
    p = np.asarray(p, dtype=float)
    p_sorted = np.sort(p)
    k = max(1, int(np.ceil(len(p_sorted) * frac)))
    return float(p_sorted[-k:].mean()), k


# ----------------------------
# 3) Plot -> return PNG bytes (Streamlit-friendly)
# ----------------------------
def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

def make_timeline_plot(times, p_cal, top_idx):
    fig = plt.figure(figsize=(10, 4))
    plt.plot(times, p_cal, marker="o", linewidth=1)
    plt.scatter(times[top_idx], p_cal[top_idx], s=80)
    plt.ylim(0, 1)
    plt.title("Risk timeline (Platt-calibrated) — TopK highlighted")
    plt.xlabel("Time (s) — window start")
    plt.ylabel("P(Abnormal) (Platt-calibrated)")
    plt.tight_layout()
    return fig_to_png_bytes(fig)

def make_logmel_plot(mel):
    fig = plt.figure(figsize=(10, 4))
    plt.imshow(mel, aspect="auto", origin="lower")
    plt.title("Top suspicious window — log-mel spectrogram")
    plt.xlabel("Frames")
    plt.ylabel("Mel bins")
    plt.colorbar()
    plt.tight_layout()
    return fig_to_png_bytes(fig)

def make_saliency_plot(model, x_one):
    # x_one shape: (1, T, 128)
    x_in = tf.convert_to_tensor(x_one, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_in)
        pred = model(x_in, training=False)
        score = pred[0, 0]
    grads = tape.gradient(score, x_in).numpy()[0]  # (T,128)
    sal = np.abs(grads)
    sal = sal / (sal.max() + 1e-8)

    fig = plt.figure(figsize=(10, 4))
    plt.imshow(sal.T, aspect="auto", origin="lower")
    plt.title("Saliency heatmap (gradient)")
    plt.xlabel("Frames")
    plt.ylabel("Mel bins")
    plt.colorbar()
    plt.tight_layout()
    return fig_to_png_bytes(fig)


# ----------------------------
# 4) Core explain function (same as yours)
# ----------------------------
def explain_wav(fp, cfg, platt, model, compute_saliency=False):
    sr         = int(cfg["SR"])
    win_sec    = float(cfg["WIN_SEC"])
    hop_sec    = float(cfg["HOP_SEC"])
    topk_frac  = float(cfg["TOPK_FRAC"])
    threshold  = float(cfg["THRESHOLD"])
    n_mels     = int(cfg["N_MELS"])
    hop_length = int(cfg["HOP_LENGTH"])
    n_fft      = int(cfg["N_FFT"])

    # Load audio
    y, _ = librosa.load(fp, sr=sr, mono=True)

    # Windows
    y, idx = sliding_window_indices(y, sr, win_sec, hop_sec)
    wins = [y[s:e] for s, e in idx]

    # Features
    mels = []
    X_bg = []
    for w in wins:
        mel = logmel_from_audio(w, sr, n_fft, hop_length, n_mels)  # (128, T)
        mels.append(mel)
        X_bg.append(mel.T)  # (T, 128)

    X_bg = np.stack(X_bg, axis=0)  # (nwin, T, 128)

    # Predict raw per-window probabilities
    p_raw = model.predict(X_bg, verbose=0).ravel()

    # Calibrate window probs
    p_cal = platt.predict_proba(p_raw.reshape(-1, 1))[:, 1]

    # Top-K aggregation
    score_topk, k = topk_mean(p_cal, topk_frac)
    top_idx = np.argsort(p_cal)[-k:]
    top_i = int(top_idx[-1])

    # Final label
    label = "Abnormal (COPD-like)" if score_topk >= threshold else "Normal"

    # Borderline (optional message for UI)
    borderline = abs(score_topk - threshold) < 0.03

    # XAI images
    times = np.array([s / sr for s, _ in idx])
    timeline_png = make_timeline_plot(times, p_cal, top_idx)
    logmel_png   = make_logmel_plot(mels[top_i])

    saliency_png = None
    if compute_saliency:
        saliency_png = make_saliency_plot(model, X_bg[top_i:top_i+1])

    return {
        "label": label,
        "topk_risk": float(score_topk),
        "threshold": float(threshold),
        "borderline": bool(borderline),
        "n_windows": int(len(idx)),
        "k": int(k),
        "top_idx": top_idx.tolist(),
        "top_window": {
            "index": int(top_i),
            "start_sec": float(idx[top_i][0] / sr),
            "end_sec": float(idx[top_i][1] / sr),
            "prob": float(p_cal[top_i]),
        },
        "timeline_png": timeline_png,
        "logmel_png": logmel_png,
        "saliency_png": saliency_png,
    }


# ----------------------------
# 5) Streamlit-friendly wrapper (THIS is what app.py should call)
# ----------------------------
def explain_wav_file(fp, compute_saliency=False, base_dir="."):
    cfg, platt, model = load_assets(base_dir=base_dir)
    return explain_wav(fp, cfg, platt, model, compute_saliency=compute_saliency)
