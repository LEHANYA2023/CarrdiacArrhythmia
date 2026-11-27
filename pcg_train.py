"""
PCG (heart sound) Normal/Abnormal detection with a hybrid CNN-LSTM.

Dataset: PhysioNet/CinC Challenge 2016 (training-a ... training-f)
    Download: https://physionet.org/content/challenge-2016/1.0.0/
    Expected layout:
        DATA_DIR/
            training-a/a0001.wav, ..., REFERENCE.csv
            training-b/...
            ...
    REFERENCE.csv rows: <record_name>,<label>   (-1 = normal, 1 = abnormal)

Pipeline (matches the paper's Fig. 1):
    load -> bandpass filter -> resample -> normalize -> segment
         -> feature extraction (MFCC + delta + spectral features)
         -> CNN (local patterns) -> LSTM (temporal) -> Dense -> Sigmoid

Install:
    pip install numpy scipy librosa scikit-learn tensorflow matplotlib

Run:
    python pcg_train.py --data_dir /path/to/challenge-2016 --epochs 50
"""

import argparse
import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, callbacks

# ----------------------------- configuration -----------------------------
TARGET_SR = 1000          # Hz; heart sounds carry little energy above 500 Hz
BAND = (25, 400)          # Hz bandpass for PCG
SEG_SEC = 5.0             # segment length in seconds
SEG_STEP_SEC = 2.5        # 50% overlap
N_MFCC = 20
N_FFT = 256
HOP = 64
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------ preprocessing ------------------------------
def bandpass(x, sr, low=BAND[0], high=BAND[1], order=4):
    nyq = sr / 2.0
    high = min(high, nyq * 0.99)
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def preprocess(path):
    """Load wav, resample, bandpass (noise/baseline removal), normalize."""
    x, sr = librosa.load(path, sr=None, mono=True)
    if sr != TARGET_SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR)
    x = bandpass(x, TARGET_SR)
    x = x - np.mean(x)
    x = x / (np.std(x) + 1e-8)           # z-score normalization
    return x.astype(np.float32)


def segment(x, sr=TARGET_SR, seg_sec=SEG_SEC, step_sec=SEG_STEP_SEC):
    """Fixed-length overlapping windows; short signals are zero-padded."""
    seg_len, step = int(seg_sec * sr), int(step_sec * sr)
    if len(x) < seg_len:
        x = np.pad(x, (0, seg_len - len(x)))
    segs = [x[i:i + seg_len] for i in range(0, len(x) - seg_len + 1, step)]
    return np.stack(segs)


# --------------------------- feature extraction ---------------------------
def extract_features(seg, sr=TARGET_SR):
    """
    Returns a (time_frames, n_features) matrix for one segment.
    Features per frame: MFCC (20) + delta (20) + spectral centroid,
    bandwidth, rolloff, ZCR, RMS (5) = 45
    """
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=N_MFCC,
                                n_fft=N_FFT, hop_length=HOP, n_mels=40)
    delta = librosa.feature.delta(mfcc)
    centroid = librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP)
    bandwidth = librosa.feature.spectral_bandwidth(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP)
    rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(seg, frame_length=N_FFT, hop_length=HOP)
    rms = librosa.feature.rms(y=seg, frame_length=N_FFT, hop_length=HOP)
    feats = np.vstack([mfcc, delta, centroid, bandwidth, rolloff, zcr, rms])
    return feats.T.astype(np.float32)    # (T, F)


# ------------------------------ data loading ------------------------------
def load_dataset(data_dir):
    """Returns X (N,T,F), y (N,), groups (N,) = record id (for leak-free split)."""
    X, y, groups = [], [], []
    ref_files = glob.glob(os.path.join(data_dir, "training-*", "REFERENCE.csv"))
    if not ref_files:
        raise FileNotFoundError("No training-*/REFERENCE.csv found under " + data_dir)

    rec_id = 0
    for ref in sorted(ref_files):
        folder = os.path.dirname(ref)
        with open(ref) as f:
            for line in f:
                name, label = line.strip().split(",")[:2]
                wav = os.path.join(folder, name + ".wav")
                if not os.path.exists(wav):
                    continue
                lab = 1 if int(label) == 1 else 0     # 1 = abnormal, 0 = normal
                try:
                    segs = segment(preprocess(wav))
                except Exception as e:
                    print("skip", wav, e)
                    continue
                for s in segs:
                    X.append(extract_features(s))
                    y.append(lab)
                    groups.append(rec_id)
                rec_id += 1
        print(f"loaded {folder}  (records so far: {rec_id})")

    return np.stack(X), np.array(y), np.array(groups)


def split_by_record(X, y, groups, test_size=0.2, val_size=0.1):
    """Split by recording so segments of one patient never appear in two sets."""
    rec_ids = np.unique(groups)
    rec_label = np.array([y[groups == r][0] for r in rec_ids])
    tr_ids, te_ids = train_test_split(rec_ids, test_size=test_size,
                                      stratify=rec_label, random_state=SEED)
    tr_label = np.array([y[groups == r][0] for r in tr_ids])
    tr_ids, va_ids = train_test_split(tr_ids, test_size=val_size / (1 - test_size),
                                      stratify=tr_label, random_state=SEED)
    m = lambda ids: np.isin(groups, ids)
    return (X[m(tr_ids)], y[m(tr_ids)]), (X[m(va_ids)], y[m(va_ids)]), (X[m(te_ids)], y[m(te_ids)])


# --------------------------------- model ---------------------------------
def build_model(input_shape):
    inp = layers.Input(shape=input_shape)                       # (T, F)

    # CNN block: learns local patterns (S1/S2, murmurs) along time
    x = layers.Conv1D(64, 5, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 5, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)

    # LSTM block: temporal dependencies across the cardiac cycle
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64)(x)

    # Classifier
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)             # Normal / Abnormal

    model = models.Model(inp, out, name="PCG_CNN_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


# ------------------------------- evaluation -------------------------------
def evaluate(model, X, y, groups=None, out_dir="."):
    prob = model.predict(X, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print("\n===== Test results (segment level) =====")
    print(f"Accuracy    : {accuracy_score(y, pred) * 100:.2f}%")
    print(f"Precision   : {precision_score(y, pred) * 100:.2f}%")
    print(f"Recall/Sens.: {recall_score(y, pred) * 100:.2f}%")
    print(f"Specificity : {tn / (tn + fp) * 100:.2f}%")
    print(f"F1-score    : {f1_score(y, pred) * 100:.2f}%")
    print(f"ROC-AUC     : {roc_auc_score(y, prob):.4f}")
    print("Confusion matrix [[TN FP],[FN TP]]:\n", np.array([[tn, fp], [fn, tp]]))

    # Record-level decision: average probabilities of all segments of a recording
    if groups is not None:
        recs = np.unique(groups)
        rp = np.array([prob[groups == r].mean() for r in recs])
        rl = np.array([y[groups == r][0] for r in recs])
        rpred = (rp >= 0.5).astype(int)
        print(f"\nRecord-level accuracy: {accuracy_score(rl, rpred) * 100:.2f}%")

    fpr, tpr, _ = roc_curve(y, prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, prob):.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve - PCG CNN-LSTM"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=150)
    plt.close()


def plot_history(h, out_dir="."):
    plt.figure(figsize=(6, 4))
    plt.plot(h.history["accuracy"], label="Training accuracy")
    plt.plot(h.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
    plt.title("CNN-LSTM accuracy curve"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy_curve.png"), dpi=150)
    plt.close()


# ------------------------------- inference -------------------------------
def predict_wav(model, wav_path, mu, sd):
    """Classify one new PCG recording (used by the dashboard backend)."""
    segs = segment(preprocess(wav_path))
    feats = np.stack([extract_features(s) for s in segs])
    feats = (feats - mu) / sd
    p = float(model.predict(feats, verbose=0).ravel().mean())
    return {"label": "Abnormal" if p >= 0.5 else "Normal", "probability": p}


# ---------------------------------- main ----------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out_dir", default="pcg_outputs")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    X, y, groups = load_dataset(args.data_dir)
    print("Feature tensor:", X.shape, " abnormal ratio:", y.mean().round(3))

    (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_record(X, y, groups)
    # keep test groups for record-level scoring
    te_groups = None

    # Standardize features using TRAIN statistics only
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    np.savez(os.path.join(args.out_dir, "norm_stats.npz"), mu=mu, sd=sd)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    class_weight = {0: cw[0], 1: cw[1]}

    model = build_model(Xtr.shape[1:])
    model.summary()

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
        callbacks.ModelCheckpoint(os.path.join(args.out_dir, "pcg_cnn_lstm.keras"),
                                  monitor="val_loss", save_best_only=True),
    ]
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva),
                     epochs=args.epochs, batch_size=args.batch_size,
                     class_weight=class_weight, callbacks=cbs, verbose=2)

    plot_history(hist, args.out_dir)
    evaluate(model, Xte, yte, te_groups, args.out_dir)
    model.save(os.path.join(args.out_dir, "pcg_cnn_lstm_final.keras"))
    # files used by the Flask app (pcg_cnn_lstm.py)
    model.save("pcg_model.h5")
    np.savez("pcg_norm_stats.npz", mu=mu, sd=sd)
    print("\nSaved model, curves and normalization stats to", args.out_dir)


if __name__ == "__main__":
    main()