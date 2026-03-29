import os, io, warnings, tempfile, traceback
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
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]

GENRE_INFO = {
    "blues":     {"emoji": "🎸", "desc": "Call-and-response patterns, blues scale."},
    "classical": {"emoji": "🎻", "desc": "Orchestral structures, rich harmonics."},
    "country":   {"emoji": "🤠", "desc": "Story-driven lyrics, acoustic guitar."},
    "disco":     {"emoji": "🕺", "desc": "Four-on-the-floor beats, syncopated basslines."},
    "hiphop":    {"emoji": "🎤", "desc": "Beats, sampled loops, rhythmic rap vocals."},
    "jazz":      {"emoji": "🎷", "desc": "Improvisation, swing rhythms, complex harmonies."},
    "metal":     {"emoji": "🤘", "desc": "Distorted guitars, fast tempos, aggressive drumming."},
    "pop":       {"emoji": "🎧", "desc": "Hook-driven melodies, repetition, broad appeal."},
    "reggae":    {"emoji": "🌿", "desc": "Offbeat rhythmic accents, bass-heavy grooves."},
    "rock":      {"emoji": "⚡", "desc": "Guitar-driven music with a backbeat."},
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
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="#0d0d10")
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
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="#0d0d10")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def load_model_and_predict(X):
    import joblib
    results = {}

    rf_path = os.path.join(os.path.dirname(__file__), "..", "models", "rf_model.joblib")
    if os.path.exists(rf_path):
        try:
            rf = joblib.load(rf_path)
            probs = rf.predict_proba(X)[0]
            results["Random Forest"] = probs.tolist()
        except Exception as e:
            print(f"RF load error: {e}")

    mlp_path = os.path.join(os.path.dirname(__file__), "..", "models", "mlp_model.h5")
    sc_path  = os.path.join(os.path.dirname(__file__), "..", "models", "mlp_scaler.joblib")
    if os.path.exists(mlp_path) and os.path.exists(sc_path):
        try:
            import tensorflow as tf
            scaler = joblib.load(sc_path)
            model  = tf.keras.models.load_model(mlp_path)
            Xs     = scaler.transform(X)
            probs  = model.predict(Xs, verbose=0)[0]
            results["MLP Neural Net"] = probs.tolist()
        except Exception as e:
            print(f"MLP load error: {e}")

    if not results:
        rng   = np.random.default_rng(42)
        probs = rng.dirichlet(np.ones(10) * 0.5)
        results["Demo (no model)"] = probs.tolist()

    return results


@app.route("/")
def index():
    return render_template("index.html", genres=GENRES, genre_info=GENRE_INFO)


@app.route("/predict", methods=["POST"])
def predict():
    tmp_path = None
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file uploaded"}), 400

        file = request.files["audio"]
        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        allowed = (".wav", ".mp3", ".ogg", ".flac")
        if not file.filename.lower().endswith(allowed):
            return jsonify({"error": "Unsupported format. Use WAV, MP3, OGG or FLAC."}), 400

        # ── Save to temp file (Windows-safe) ──────────────────
        suffix = os.path.splitext(file.filename)[1]
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(tmp_fd)
        file.save(tmp_path)

        print(f"[INFO] Saved temp file: {tmp_path} ({os.path.getsize(tmp_path)} bytes)")

        # ── Load audio ────────────────────────────────────────
        y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
        print(f"[INFO] Loaded audio: {len(y)} samples at {sr} Hz")

        duration = librosa.get_duration(y=y, sr=sr)

        # ── Extract features ──────────────────────────────────
        X = extract_features(y, sr)
        print(f"[INFO] Features extracted: shape {X.shape}")

        # ── Predict ───────────────────────────────────────────
        model_results = load_model_and_predict(X)
        print(f"[INFO] Models used: {list(model_results.keys())}")

        # ── Visualisations ────────────────────────────────────
        spec_b64 = generate_spectrogram_b64(y, sr)
        wave_b64 = generate_waveform_b64(y, sr)

        primary_model = list(model_results.keys())[0]
        primary_probs = model_results[primary_model]
        top_idx   = int(np.argmax(primary_probs))
        top_genre = GENRES[top_idx]

        breakdown = sorted([
            {"genre": g, "prob": round(primary_probs[i] * 100, 1)}
            for i, g in enumerate(GENRES)
        ], key=lambda x: -x["prob"])

        comparisons = {
            model: sorted([
                {"genre": GENRES[i], "prob": round(p * 100, 1)}
                for i, p in enumerate(probs)
            ], key=lambda x: -x["prob"])
            for model, probs in model_results.items()
        }

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

        return jsonify({
            "genre":       top_genre,
            "confidence":  round(primary_probs[top_idx] * 100, 1),
            "model":       primary_model,
            "breakdown":   breakdown,
            "comparisons": comparisons,
            "spectrogram": spec_b64,
            "waveform":    wave_b64,
            "stats": {
                "duration": round(duration, 1),
                "tempo":    round(float(tempo), 1),
                "zcr":      0.0,
                "sr":       sr,
            },
            "info": GENRE_INFO[top_genre],
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {str(e)}"}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)