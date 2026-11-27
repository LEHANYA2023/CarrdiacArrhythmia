"""
MOCK training for the PCG model (demo only, NOT for research results).

Creates synthetic heart sounds:
  Normal   : regular S1/S2 beats
  Abnormal : irregular timing + a noisy murmur between S1 and S2
Then trains the same CNN-LSTM and saves the files the Flask app loads:
  pcg_model.h5, pcg_norm_stats.npz

Run (from the folder containing pcg_train.py and app.py):
    python mock_train.py
"""
import numpy as np
import tensorflow as tf
from scipy.signal import butter, sosfiltfilt

from pcg_train import build_model, extract_features, TARGET_SR, SEG_SEC

rng = np.random.default_rng(0)
N = int(TARGET_SR * SEG_SEC)
t_burst = lambda d: np.arange(int(d * TARGET_SR)) / TARGET_SR


def burst(freq, dur):
    t = t_burst(dur)
    return np.sin(2 * np.pi * freq * t) * np.exp(-t * (4.0 / dur))


def make_segment(abnormal):
    x = np.zeros(N)
    hr = rng.uniform(55, 95)
    rr = 60.0 / hr
    sys_gap = rng.uniform(0.28, 0.34)
    t = rng.uniform(0.1, 0.4)
    while t < SEG_SEC - 0.6:
        jitter = rng.normal(0, 0.12 if abnormal else 0.01)
        i1 = int((t + jitter) * TARGET_SR)
        i2 = int((t + jitter + sys_gap) * TARGET_SR)
        s1, s2 = burst(50, 0.12), burst(70, 0.09)
        if 0 <= i1 and i1 + len(s1) < N:
            x[i1:i1 + len(s1)] += s1
        if 0 <= i2 and i2 + len(s2) < N:
            x[i2:i2 + len(s2)] += 0.7 * s2
        if abnormal:                                   # systolic murmur
            a, b = i1 + len(s1), i2
            if 0 < a < b < N:
                sos = butter(3, [120, 400], btype="band", fs=TARGET_SR, output="sos")
                x[a:b] += sosfiltfilt(sos, rng.normal(0, 1, b - a + 60))[30:30 + b - a] * rng.uniform(0.15, 0.35)
        t += rr
    x += rng.normal(0, 0.03, N)
    return (x - x.mean()) / (x.std() + 1e-8)


def main(n_per_class=300, epochs=15):
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            X.append(extract_features(make_segment(bool(label))))
            y.append(label)
    X, y = np.stack(X), np.array(y)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(0.8 * len(X))
    mu = X[:split].mean(axis=(0, 1), keepdims=True)
    sd = X[:split].std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mu) / sd

    model = build_model(X.shape[1:])
    model.fit(X[:split], y[:split], validation_data=(X[split:], y[split:]),
              epochs=epochs, batch_size=32, verbose=2)
    loss, acc, auc = model.evaluate(X[split:], y[split:], verbose=0)
    print(f"\nMock validation accuracy: {acc * 100:.1f}%  (synthetic data, demo only)")

    model.save("pcg_model.h5")
    np.savez("pcg_norm_stats.npz", mu=mu, sd=sd)
    print("Saved pcg_model.h5 and pcg_norm_stats.npz")


if __name__ == "__main__":
    main()