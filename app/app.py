"""
app.py  —  Music Genre Classifier  |  Flask Web App
====================================================
Run:
    python app/app.py
Then open: http://localhost:5000
"""

import os, io, warnings, tempfile
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display
from flask import Flask, render_template, request, jsonify
import base64

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB max upload

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]

GENRE_INFO = {
    "blues":     {"emoji": "🎸", "desc": "Call-and-response patterns, blues scale, rooted in African-American folk traditions."},
    "classical": {"emoji": "🎻", "desc": "Orchestral structures, rich harmonics, dynamic range across baroque to modern eras."},
    "country":   {"emoji": "🤠", "desc": "Story-driven lyrics, acoustic guitar, fiddle and a distinctive twang."},
    "disco":     {"emoji": "🕺", "desc": "Four-on-the-floor beats, syncopated basslines and lush orchestration."},
    "hiphop":    {"emoji": "🎤", "desc": "Beats, sampled loops, rhythmic rap vocals and urban-rooted production."},
    "jazz":      {"emoji": "🎷", "desc": "Improvisation, swing rhythms, complex harmonies and expressive freedom."},
    "metal":     {"emoji": "🤘", "desc": "Distorted guitars, fast tempos, aggressive drumming and powerful vocals."},
    "pop":       {"emoji": "🎧", "desc": "Hook-driven melodies, repetition and broad mainstream appeal."},
    "reggae":    {"emoji": "🌿", "desc": "Offbeat rhythmic accents, bass-heavy grooves and socially conscious lyrics."},
    "rock":      {"emoji": "⚡", "desc": "Guitar-driven music with a backbeat spanning soft to hard rock across decades."},
}

SAMPLE_RATE = 22050
DURATION    = 30
N_MFCC      = 40
N_MELS      = 128
HOP_LENGTH  = 512


def extract_features(y, sr):
    feats = []
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    for i in range(N_MFCC):
        feats += [float(np.mean(mfcc[i])), float(np.std(mfcc[i]))]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats += [float(np.mean(chroma)), float(np.std(chroma))]
    spec_c = librosa.feature.spectral_centroid(y=y, sr=sr)
    feats += [float(np.mean(spec_c)), float(np.std(spec_c))]
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    feats += [float(np.mean(spec_bw)), float(np.std(spec_bw))]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats += [float(np.mean(rolloff)), float(np.std(rolloff))]
    zcr = librosa.feature.zero_crossing_rate(y)
    feats += [float(np.mean(zcr)), float(np.std(zcr))]
    rms = librosa.feature.rms(y=y)
    feats += [float(np.mean(rms)), float(np.std(rms))]
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    feats += [float(tempo)]
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    feats += [float(np.mean(mel_db)), float(np.std(mel_db))]
    return np.array(feats, dtype=np.float32).reshape(1, -1)


def generate_spectrogram_b64(y, sr):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor("#0d0d10")
    ax.set_facecolor("#0d0d10")
    librosa.display.specshow(mel_db, sr=sr, hop_length=HOP_LENGTH,
                              x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    ax.tick_params(colors="#5a5855")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a38")
    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor="#0d0d10")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_waveform_b64(y, sr):
    fig, ax = plt.subplots(figsize=(8, 2))
    fig.patch.set_facecolor("#0d0d10")
    ax.set_facecolor("#0d0d10")
    times = np.linspace(0, len(y) / sr, len(y))
    ax.plot(times, y, color="#f0823c", linewidth=0.4, alpha=0.85)
    ax.fill_between(times, y, alpha=0.15, color="#f0823c")
    ax.tick_params(colors="#5a5855")
    ax.set_xlabel("Time (s)", color="#5a5855", fontsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a38")
    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor="#0d0d10")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def load_model_and_predict(X):
    """
    Try to load a trained model. Falls back to a demo random prediction
    if no models are found (useful before training is done).
    """
    import joblib

    rf_path  = os.path.join(os.path.dirname(__file__), "..", "models", "rf_model.joblib")
    mlp_path = os.path.join(os.path.dirname(__file__), "..", "models", "mlp_model.keras")
    sc_path  = os.path.join(os.path.dirname(__file__), "..", "models", "mlp_scaler.joblib")

    results = {}

    # Random Forest
    if os.path.exists(rf_path):
        rf = joblib.load(rf_path)
        probs = rf.predict_proba(X)[0]
        results["Random Forest"] = probs.tolist()

    # MLP
    if os.path.exists(mlp_path) and os.path.exists(sc_path):
        import tensorflow as tf
        scaler = joblib.load(sc_path)
        model  = tf.keras.models.load_model(mlp_path)
        Xs = scaler.transform(X)
        probs = model.predict(Xs, verbose=0)[0]
        results["MLP Neural Net"] = probs.tolist()

    # Demo fallback
    if not results:
        rng   = np.random.default_rng(int(np.sum(np.abs(X))))
        probs = rng.dirichlet(np.ones(10) * 0.5)
        results["Demo (no model)"] = probs.tolist()

    return results


@app.route("/")
def index():
    return render_template("index.html", genres=GENRES, genre_info=GENRE_INFO)


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    file = request.files["audio"]
    if not file.filename.lower().endswith((".wav", ".mp3", ".ogg", ".flac")):
        return jsonify({"error": "Unsupported format. Use WAV, MP3, OGG or FLAC."}), 400

    # Save temp file
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        duration = librosa.get_duration(y=y, sr=sr)

        X = extract_features(y, sr)
        model_results = load_model_and_predict(X)

        spec_b64 = generate_spectrogram_b64(y, sr)
        wave_b64 = generate_waveform_b64(y, sr)

        # Use first available model for primary result
        primary_model = list(model_results.keys())[0]
        primary_probs = model_results[primary_model]
        top_idx  = int(np.argmax(primary_probs))
        top_genre = GENRES[top_idx]

        # Build all-genre breakdown
        breakdown = [
            {"genre": g, "prob": round(primary_probs[i] * 100, 1)}
            for i, g in enumerate(GENRES)
        ]
        breakdown.sort(key=lambda x: -x["prob"])

        # All model comparisons
        comparisons = {
            model: [
                {"genre": GENRES[i], "prob": round(p * 100, 1)}
                for i, p in enumerate(probs)
            ]
            for model, probs in model_results.items()
        }

        # Audio stats
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=1)
        zcr  = float(np.mean(librosa.feature.zero_crossing_rate(y)))

        return jsonify({
            "genre":         top_genre,
            "confidence":    round(primary_probs[top_idx] * 100, 1),
            "model":         primary_model,
            "breakdown":     breakdown,
            "comparisons":   comparisons,
            "spectrogram":   spec_b64,
            "waveform":      wave_b64,
            "stats": {
                "duration": round(duration, 1),
                "tempo":    round(float(tempo), 1),
                "zcr":      round(zcr * 1000, 2),
                "sr":       sr,
            },
            "info": GENRE_INFO[top_genre],
        })

    except Exception as e:
        import traceback
        traceback.print_exc()          # prints full error in terminal
        return jsonify({"error": str(e)}), 500

    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
