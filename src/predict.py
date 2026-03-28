"""
predict.py
==========
Predict the genre of a new audio file using either:
  - A trained tabular model (Random Forest or MLP) on MFCC features
  - A trained CNN model on the mel-spectrogram image

Usage:
    python src/predict.py --file path/to/song.wav --model rf
    python src/predict.py --file path/to/song.wav --model mlp
    python src/predict.py --file path/to/song.wav --model cnn
"""

import os, warnings, argparse
warnings.filterwarnings("ignore")

import numpy as np
import librosa
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]
SAMPLE_RATE = 22050
DURATION    = 30
N_MFCC      = 40
N_MELS      = 128
HOP_LENGTH  = 512
IMG_SIZE    = (128, 128)


def extract_features(file_path: str) -> np.ndarray:
    """Extract the same tabular features used during training."""
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    feats = []

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    for i in range(N_MFCC):
        feats += [np.mean(mfcc[i]), np.std(mfcc[i])]

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats += [np.mean(chroma), np.std(chroma)]

    spec_c = librosa.feature.spectral_centroid(y=y, sr=sr)
    feats += [np.mean(spec_c), np.std(spec_c)]

    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    feats += [np.mean(spec_bw), np.std(spec_bw)]

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats += [np.mean(rolloff), np.std(rolloff)]

    zcr = librosa.feature.zero_crossing_rate(y)
    feats += [np.mean(zcr), np.std(zcr)]

    rms = librosa.feature.rms(y=y)
    feats += [np.mean(rms), np.std(rms)]

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    feats += [float(tempo)]

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    feats += [np.mean(mel_db), np.std(mel_db)]

    return np.array(feats, dtype=np.float32).reshape(1, -1)


def audio_to_spectrogram_array(file_path: str) -> np.ndarray:
    """Convert audio to a (1, H, W, 3) float32 array for CNN inference."""
    from PIL import Image
    import io

    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(4, 4), dpi=56)
    librosa.display.specshow(mel_db, sr=sr, hop_length=HOP_LENGTH,
                              x_axis="time", y_axis="mel", ax=ax)
    ax.set_axis_off()
    plt.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr[np.newaxis, ...]   # shape (1, H, W, 3)


def predict_rf(file_path: str):
    rf     = joblib.load("models/rf_model.joblib")
    scaler = None
    X = extract_features(file_path)
    probs = rf.predict_proba(X)[0]
    classes = GENRES
    return classes, probs


def predict_mlp(file_path: str):
    import tensorflow as tf
    model  = tf.keras.models.load_model("models/mlp_model.keras")
    scaler = joblib.load("models/mlp_scaler.joblib")
    X = scaler.transform(extract_features(file_path))
    probs = model.predict(X, verbose=0)[0]
    return GENRES, probs


def predict_cnn(file_path: str):
    import tensorflow as tf
    model = tf.keras.models.load_model("models/cnn_best.keras")
    X = audio_to_spectrogram_array(file_path)
    probs = model.predict(X, verbose=0)[0]
    return GENRES, probs


def show_results(file_path, classes, probs, model_name):
    top_idx = np.argmax(probs)
    print(f"\n{'─'*50}")
    print(f"  File  : {os.path.basename(file_path)}")
    print(f"  Model : {model_name.upper()}")
    print(f"\n  🎵 Predicted Genre : {classes[top_idx].upper()}")
    print(f"  Confidence         : {probs[top_idx]*100:.1f}%")
    print(f"\n  Top-3 Predictions:")
    top3 = np.argsort(probs)[::-1][:3]
    for rank, idx in enumerate(top3, 1):
        bar = "█" * int(probs[idx] * 30)
        print(f"    {rank}. {classes[idx]:<12} {probs[idx]*100:5.1f}%  {bar}")
    print(f"{'─'*50}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict music genre")
    parser.add_argument("--file",  required=True, help="Path to .wav audio file")
    parser.add_argument("--model", choices=["rf", "mlp", "cnn"], default="cnn",
                        help="Which model to use (default: cnn)")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"[ERROR] File not found: {args.file}")
        raise SystemExit(1)

    print(f"  Analysing audio …")
    if   args.model == "rf":  classes, probs = predict_rf(args.file)
    elif args.model == "mlp": classes, probs = predict_mlp(args.file)
    elif args.model == "cnn": classes, probs = predict_cnn(args.file)

    show_results(args.file, classes, probs, args.model)
