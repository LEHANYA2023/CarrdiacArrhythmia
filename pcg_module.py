"""
PCG module used by app.py (hospital Flask app).
Exposes everything app.py imports:
  predict_pcg, generate_pcg_visualization, generate_pcg_probability_chart,
  save_pcg_analysis, get_pcg_history, generate_pcg_report, classify_pcg_risk,
  get_pcg_risk_suggestions, PCG_CLASS_LABELS, PCG_RISK_GROUPS,
  PCG_RISK_SUGGESTIONS, init_pcg_tables, load_pcg_model, PCG_CONFIG

Needs pcg_train.py (preprocessing + features), and after training:
  pcg_model.h5, pcg_norm_stats.npz   (created by `python pcg_train.py ...`)
"""
import json
import os
import sqlite3
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, hilbert
from scipy.ndimage import uniform_filter1d

from pcg_train import preprocess, segment, extract_features, TARGET_SR, SEG_SEC

DB_PATH = "hospital.db"
MODEL_FILE = "pcg_model.h5"
STATS_FILE = "pcg_norm_stats.npz"

PCG_CONFIG = {"sample_rate": TARGET_SR, "duration": SEG_SEC}
PCG_CLASS_LABELS = {0: "Normal", 1: "Abnormal"}
PCG_RISK_GROUPS = {"HIGH": {1}}
PCG_RISK_SUGGESTIONS = {
    "HIGH": [
        "Consult a cardiologist for a clinical examination and echocardiography.",
        "Record symptoms such as breathlessness, chest pain, dizziness or palpitations.",
        "Avoid strenuous activity until a doctor has reviewed the findings.",
        "Repeat the heart sound recording in a quiet room to confirm the result.",
    ],
    "No Risk": ["No abnormal heart sound pattern detected. Continue routine checkups."],
}

_cache = {"model": None, "stats": None}


# ------------------------------ database ------------------------------
def init_pcg_tables():
    conn = sqlite3.connect(DB_PATH)
    # An older pcg_analysis table with a different layout breaks inserts.
    # If any needed column is missing, keep the old table under a new name.
    needed = {"upload_id", "patient_id", "doctor_id", "filename", "original_filename",
              "file_path", "file_size", "duration", "sample_rate", "class_idx",
              "class_label", "confidence", "probabilities_json", "heart_rate",
              "systolic_interval", "diastolic_interval", "viz_path", "chart_path",
              "report_path", "created_at"}
    have = {r[1] for r in conn.execute("PRAGMA table_info(pcg_analysis)").fetchall()}
    if have and not needed.issubset(have):
        conn.execute("ALTER TABLE pcg_analysis RENAME TO pcg_analysis_old_%d"
                     % int(datetime.utcnow().timestamp()))
    conn.execute("""CREATE TABLE IF NOT EXISTS pcg_analysis (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        upload_id INTEGER, patient_id INTEGER, doctor_id INTEGER,
        filename TEXT, original_filename TEXT, file_path TEXT, file_size INTEGER,
        duration REAL, sample_rate INTEGER,
        class_idx INTEGER, class_label TEXT, confidence REAL, probabilities_json TEXT,
        heart_rate REAL, systolic_interval REAL, diastolic_interval REAL,
        viz_path TEXT, chart_path TEXT, report_path TEXT, created_at TEXT)""")
    conn.commit()
    conn.close()


def save_pcg_analysis(patient_id, filename, original_filename, file_path, file_size,
                      duration, sample_rate, analysis_result, viz_path, chart_path,
                      doctor_id=None):
    """Stores the upload and the analysis. Returns (upload_id, analysis_id)."""
    init_pcg_tables()          # creates / migrates pcg_analysis if needed
    now = datetime.utcnow().isoformat()
    r = analysis_result
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO upload (patient_id, upload_type, filename, params, doctor_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (patient_id, "pcg", filename, json.dumps({"source": "pcg_wav"}), doctor_id, now))
    upload_id = cur.lastrowid
    cur.execute("""INSERT INTO pcg_analysis (upload_id, patient_id, doctor_id, filename,
        original_filename, file_path, file_size, duration, sample_rate, class_idx, class_label,
        confidence, probabilities_json, heart_rate, systolic_interval, diastolic_interval,
        viz_path, chart_path, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (upload_id, patient_id, doctor_id, filename, original_filename, file_path,
                 file_size, duration, sample_rate, r["class_idx"], r["class_label"],
                 r["confidence"], json.dumps(r["probabilities"]), r["heart_rate"],
                 r["systolic_interval"], r["diastolic_interval"], viz_path, chart_path, now))
    analysis_id = cur.lastrowid
    conn.commit()
    conn.close()
    return upload_id, analysis_id


def get_pcg_history(doctor_id=None, limit=10):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    sql = ("SELECT a.id, a.original_filename, a.class_label, a.confidence, a.heart_rate, "
           "a.report_path, a.created_at, p.name AS patient_name FROM pcg_analysis a "
           "LEFT JOIN patient p ON a.patient_id = p.id ")
    args = []
    if doctor_id:
        sql += "WHERE a.doctor_id = ? OR a.doctor_id IS NULL "
        args.append(doctor_id)
    sql += "ORDER BY a.created_at DESC LIMIT ?"
    args.append(limit)
    try:
        rows = [dict(x) for x in conn.execute(sql, args).fetchall()]
    except sqlite3.OperationalError:
        rows = []
    conn.close()
    return rows


# ------------------------------ model ------------------------------
def load_pcg_model(path=MODEL_FILE):
    if _cache["model"] is not None:
        return _cache["model"]
    if not os.path.exists(path):
        return None
    import tensorflow as tf
    _cache["model"] = tf.keras.models.load_model(path, compile=False)
    if os.path.exists(STATS_FILE):
        s = np.load(STATS_FILE)
        _cache["stats"] = (s["mu"], s["sd"])
    return _cache["model"]


def _beats(x, sr=TARGET_SR):
    """Find S1/S2 sounds from the Hilbert envelope. Returns list of (time_s, 'S1'/'S2'), envelope."""
    env = np.abs(hilbert(x))
    env = uniform_filter1d(env, int(0.03 * sr))
    peaks, _ = find_peaks(env, height=np.mean(env) + 0.5 * np.std(env), distance=int(0.2 * sr))
    if len(peaks) < 4:
        return [], env
    gaps = np.diff(peaks) / sr
    s1_first = np.mean(gaps[0::2]) < np.mean(gaps[1::2])   # systole is shorter than diastole
    kinds = ["S1", "S2"] if s1_first else ["S2", "S1"]
    return [(float(p / sr), kinds[i % 2]) for i, p in enumerate(peaks)], env


def _timing(sounds):
    t = [s[0] for s in sounds]
    if len(t) < 4:
        return 0.0, 0.0, 0.0
    sys_, dia, cyc = [], [], []
    for i in range(len(sounds) - 1):
        gap = (t[i + 1] - t[i]) * 1000
        if sounds[i][1] == "S1" and sounds[i + 1][1] == "S2":
            sys_.append(gap)
        elif sounds[i][1] == "S2" and sounds[i + 1][1] == "S1":
            dia.append(gap)
    s1 = [s[0] for s in sounds if s[1] == "S1"]
    if len(s1) > 1:
        cyc = np.diff(s1)
    hr = 60.0 / float(np.median(cyc)) if len(cyc) else 0.0
    return round(hr, 1), round(float(np.median(sys_)), 1) if sys_ else 0.0, \
        round(float(np.median(dia)), 1) if dia else 0.0


def predict_pcg(file_path, model=None):
    model = model or load_pcg_model()
    if model is None:
        return {"error": "Model not loaded", "class_label": "Unknown"}
    try:
        x = preprocess(file_path)
        feats = np.stack([extract_features(s) for s in segment(x)])
        if _cache["stats"] is not None:
            mu, sd = _cache["stats"]
            feats = (feats - mu) / sd
        p = float(model.predict(feats, verbose=0).ravel().mean())   # mean over segments
        idx = int(p >= 0.5)
        sounds, _ = _beats(x)
        hr, sysi, diai = _timing(sounds)
        return {
            "class_idx": idx, "class_label": PCG_CLASS_LABELS[idx],
            "confidence": round(max(p, 1 - p) * 100, 1),
            "probabilities": {"Normal": round((1 - p) * 100, 1), "Abnormal": round(p * 100, 1)},
            "heart_rate": hr, "systolic_interval": sysi, "diastolic_interval": diai,
        }
    except Exception as e:
        return {"error": str(e), "class_label": "Unknown"}


def classify_pcg_risk(class_idx):
    for level, members in PCG_RISK_GROUPS.items():
        if class_idx in members:
            return level
    return "No Risk"


def get_pcg_risk_suggestions(level):
    return PCG_RISK_SUGGESTIONS.get(level, ["No information available."])


# ------------------------------ plots ------------------------------
def generate_pcg_visualization(file_path):
    """Waveform + envelope + S1/S2 markers. Returns (png_path, heart_sounds)."""
    x = preprocess(file_path)[: int(8 * TARGET_SR)]
    sounds, env = _beats(x)
    t = np.arange(len(x)) / TARGET_SR
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t, x, color="#0b7a75", lw=0.7, label="PCG")
    ax.plot(t, env, color="#999", lw=1, label="Envelope")
    for ts, k in sounds:
        ax.axvline(ts, color="#c2271d" if k == "S1" else "#1f5fbf", ls="--", lw=0.8)
        ax.text(ts, ax.get_ylim()[1] * 0.9, k, ha="center", fontsize=8)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (normalized)")
    ax.set_title("Phonocardiogram with detected S1 / S2"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    os.makedirs("static", exist_ok=True)
    path = f"static/pcg_viz_{int(datetime.utcnow().timestamp() * 1000)}.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    return path, [{"time": round(a, 3), "type": b} for a, b in sounds]


def generate_pcg_probability_chart(probabilities):
    fig, ax = plt.subplots(figsize=(4, 3))
    labels = list(probabilities.keys()); vals = list(probabilities.values())
    ax.bar(labels, vals, color=["#1b7f4b" if l == "Normal" else "#c2271d" for l in labels])
    ax.set_ylim(0, 100); ax.set_ylabel("Probability (%)"); ax.set_title("PCG classification")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center")
    fig.tight_layout()
    path = f"static/pcg_prob_{int(datetime.utcnow().timestamp() * 1000)}.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


# ------------------------------ PDF report ------------------------------
def generate_pcg_report(report_path, patient_name, class_label, confidence, probabilities,
                        heart_rate, systolic_interval, diastolic_interval, risk_level,
                        risk_suggestions, viz_path=None, chart_path=None):
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        st = getSampleStyleSheet()
        doc = SimpleDocTemplate(report_path, pagesize=letter, topMargin=36, bottomMargin=36)
        bad = class_label != "Normal"
        el = [Paragraph("Phonocardiogram (PCG) Analysis Report", st["Title"]),
              Paragraph(f"<b>Patient:</b> {patient_name or 'N/A'}", st["Normal"]),
              Paragraph(f"<b>Result:</b> <font color='{'#c2271d' if bad else '#1b7f4b'}'>"
                        f"{class_label}</font> ({confidence}% confidence)", st["Normal"]),
              Paragraph(f"<b>Risk level:</b> {risk_level}", st["Normal"]), Spacer(1, 10)]
        rows = [["Parameter", "Value"], ["Heart rate", f"{heart_rate} bpm"],
                ["Systolic interval (S1-S2)", f"{systolic_interval} ms"],
                ["Diastolic interval (S2-S1)", f"{diastolic_interval} ms"],
                ["Normal probability", f"{probabilities.get('Normal', 0)}%"],
                ["Abnormal probability", f"{probabilities.get('Abnormal', 0)}%"]]
        tb = Table(rows, colWidths=[3 * inch, 3 * inch])
        tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b7a75")),
                                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
        el += [tb, Spacer(1, 10)]
        for p in (viz_path, chart_path):
            if p and os.path.exists(p):
                el.append(Image(p, width=6.5 * inch if p == viz_path else 3 * inch,
                                height=2.1 * inch if p == viz_path else 2.2 * inch))
        el.append(Paragraph("<b>Recommendations</b>", st["Heading3"]))
        for s in risk_suggestions:
            el.append(Paragraph("• " + s, st["Normal"]))
        el.append(Spacer(1, 10))
        el.append(Paragraph("<i>Automated screening output. Not a diagnosis; clinical review required.</i>",
                            st["Italic"]))
        doc.build(el)
        return report_path
    except Exception as e:
        print("PCG report failed:", e)
        return None