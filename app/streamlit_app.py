"""
streamlit_app.py  —  Music Genre Classifier  (Streamlit version)
=================================================================
Alternative to the Flask app. Great for quick demos.

Run:
    cd music_genre_classifier
    streamlit run app/streamlit_app.py
"""

import io, warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GENRES = [
    "blues","classical","country","disco","hiphop",
    "jazz","metal","pop","reggae","rock"
]
GENRE_EMOJI = {
    "blues":"🎸","classical":"🎻","country":"🤠","disco":"🪩",
    "hiphop":"🎤","jazz":"🎺","metal":"🤘","pop":"🎵",
    "reggae":"🌴","rock":"🎙️",
}
SAMPLE_RATE = 22050; DURATION = 30; N_MFCC = 40; N_MELS = 128; HOP_LENGTH = 512; IMG_SIZE=(128,128)

st.set_page_config(page_title="Music Genre Classifier", page_icon="🎵", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&display=swap');
h1 { font-family: 'Syne', sans-serif !important; }
.stProgress > div > div > div > div { background-color: #e8ff47; }
</style>
""", unsafe_allow_html=True)

st.title("🎵 Music Genre Classifier")
st.caption("Upload a WAV file and let the model identify the genre.")
st.divider()

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    model_choice = st.radio(
        "Model",
        ["CNN (Spectrogram)", "MLP (MFCC)", "Random Forest (MFCC)"],
        index=0
    )
    st.divider()
    st.markdown("**About**")
    st.markdown("Trained on the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) — 1000 songs across 10 genres.")
    st.markdown("Expected accuracy: CNN ~90%, MLP ~82%, RF ~80%")

# ── File upload ──────────────────────────────────────────────
uploaded = st.file_uploader("Drop a .wav file here", type=["wav","mp3","ogg","flac"])

if uploaded:
    audio_bytes = uploaded.read()
    st.audio(audio_bytes, format="audio/wav")

    with st.spinner("Extracting features…"):
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=SAMPLE_RATE, duration=DURATION, mono=True)

    col1, col2 = st.columns(2)

    # Spectrogram
    with col1:
        st.subheader("Mel Spectrogram")
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        fig, ax = plt.subplots(figsize=(6, 3))
        librosa.display.specshow(mel_db, sr=sr, hop_length=HOP_LENGTH,
                                  x_axis="time", y_axis="mel", ax=ax, cmap="magma")
        fig.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
        ax.set_title("Mel Spectrogram", fontsize=10)
        st.pyplot(fig); plt.close(fig)

    # Waveform
    with col2:
        st.subheader("Waveform")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        librosa.display.waveshow(y, sr=sr, ax=ax2, color="#e8ff47", alpha=0.85)
        ax2.set_facecolor("#0d0d0f"); fig2.patch.set_facecolor("#0d0d0f")
        ax2.tick_params(colors='gray'); ax2.spines[:].set_color('#2a2a35')
        ax2.set_title("Waveform", fontsize=10, color='white')
        st.pyplot(fig2); plt.close(fig2)

    # Predict
    st.divider()
    if st.button("🎯 Classify Genre", type="primary", use_container_width=True):
        with st.spinner("Running model…"):
            try:
                def extract_features(y, sr):
                    feats = []
                    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
                    for i in range(N_MFCC):
                        feats += [np.mean(mfcc[i]), np.std(mfcc[i])]
                    for fn in [librosa.feature.chroma_stft, librosa.feature.spectral_centroid,
                                librosa.feature.spectral_bandwidth, librosa.feature.spectral_rolloff,
                                librosa.feature.zero_crossing_rate, librosa.feature.rms]:
                        v = fn(y=y, sr=sr) if fn != librosa.feature.zero_crossing_rate else fn(y)
                        feats += [np.mean(v), np.std(v)]
                    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
                    feats.append(float(tempo))
                    mel2 = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
                    mel_db2 = librosa.power_to_db(mel2, ref=np.max)
                    feats += [np.mean(mel_db2), np.std(mel_db2)]
                    return np.array(feats, dtype=np.float32).reshape(1, -1)

                if "CNN" in model_choice:
                    import tensorflow as tf
                    from PIL import Image
                    model = tf.keras.models.load_model("models/cnn_best.keras")
                    fig3, ax3 = plt.subplots(figsize=(4,4), dpi=56)
                    librosa.display.specshow(librosa.power_to_db(
                        librosa.feature.melspectrogram(y=y,sr=sr,n_mels=N_MELS,hop_length=HOP_LENGTH), ref=np.max),
                        sr=sr, hop_length=HOP_LENGTH, ax=ax3)
                    ax3.set_axis_off(); plt.tight_layout(pad=0)
                    buf = io.BytesIO(); fig3.savefig(buf, format="png", bbox_inches="tight", pad_inches=0); plt.close(fig3)
                    buf.seek(0)
                    img = Image.open(buf).convert("RGB").resize(IMG_SIZE)
                    X = np.array(img, dtype=np.float32)[np.newaxis] / 255.0
                    probs = model.predict(X, verbose=0)[0]

                elif "MLP" in model_choice:
                    import tensorflow as tf, joblib
                    model  = tf.keras.models.load_model("models/mlp_model.keras")
                    scaler = joblib.load("models/mlp_scaler.joblib")
                    probs  = model.predict(scaler.transform(extract_features(y, sr)), verbose=0)[0]

                else:
                    import joblib
                    model = joblib.load("models/rf_model.joblib")
                    probs = model.predict_proba(extract_features(y, sr))[0]

                top_idx = int(np.argmax(probs))
                top_genre = GENRES[top_idx]

                st.success(f"{GENRE_EMOJI[top_genre]}  **{top_genre.upper()}**  —  {probs[top_idx]*100:.1f}% confidence")

                st.subheader("All genre probabilities")
                sorted_idx = np.argsort(probs)[::-1]
                for i in sorted_idx:
                    g = GENRES[i]; p = float(probs[i])
                    st.write(f"{GENRE_EMOJI[g]} **{g}**")
                    st.progress(p, text=f"{p*100:.1f}%")

            except FileNotFoundError as e:
                st.error(f"Model file not found: {e}\n\nPlease run `python src/train_tabular.py` or `python src/train_cnn.py` first.")
            except Exception as e:
                st.error(f"Error: {e}")
