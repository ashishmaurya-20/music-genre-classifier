"""
preprocess.py
=============
Extracts audio features from the GTZAN dataset.
Produces two outputs:
  1. features.csv  — tabular MFCC + chroma + spectral features
  2. spectrograms/ — mel-spectrogram PNG images (for CNN)

Usage:
    python src/preprocess.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATA_DIR        = "data/genres_original"       # path to GTZAN audio files
OUTPUT_CSV      = "data/features.csv"          # tabular features output
SPECTROGRAM_DIR = "data/spectrograms"          # spectrogram images output
SAMPLE_RATE     = 22050
DURATION        = 30                           # seconds per clip
N_MFCC          = 40
N_MELS          = 128
HOP_LENGTH      = 512
IMG_SIZE        = (224, 224)                   # spectrogram image size

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]
# ─────────────────────────────────────────────────────────────────────────────


def extract_tabular_features(file_path: str, sr: int = SAMPLE_RATE) -> dict:
    """
    Extract a rich set of audio features for tabular modelling.
    Returns a flat dict of feature_name → float.
    """
    y, sr = librosa.load(file_path, sr=sr, duration=DURATION, mono=True)

    features = {}

    # --- MFCCs (mean + std for each coefficient) ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    for i in range(N_MFCC):
        features[f"mfcc{i+1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc{i+1}_std"]  = float(np.std(mfcc[i]))

    # --- Chroma ---
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = float(np.mean(chroma))
    features["chroma_std"]  = float(np.std(chroma))

    # --- Spectral Centroid ---
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features["spectral_centroid_mean"] = float(np.mean(spec_centroid))
    features["spectral_centroid_std"]  = float(np.std(spec_centroid))

    # --- Spectral Bandwidth ---
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features["spectral_bandwidth_mean"] = float(np.mean(spec_bw))
    features["spectral_bandwidth_std"]  = float(np.std(spec_bw))

    # --- Spectral Rolloff ---
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features["rolloff_mean"] = float(np.mean(rolloff))
    features["rolloff_std"]  = float(np.std(rolloff))

    # --- Zero Crossing Rate ---
    zcr = librosa.feature.zero_crossing_rate(y)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"]  = float(np.std(zcr))

    # --- RMS Energy ---
    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"]  = float(np.std(rms))

    # --- Tempo ---
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features["tempo"] = float(tempo)

    # --- Mel Spectrogram (mean + std, flattened summary) ---
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features["mel_mean"] = float(np.mean(mel_db))
    features["mel_std"]  = float(np.std(mel_db))

    return features


def save_spectrogram_image(file_path: str, out_path: str,
                            sr: int = SAMPLE_RATE) -> None:
    """
    Load an audio file and save its mel-spectrogram as a PNG image.
    """
    y, sr = librosa.load(file_path, sr=sr, duration=DURATION, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                          hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(4, 4), dpi=56)   # ≈ 224×224 px
    librosa.display.specshow(mel_db, sr=sr, hop_length=HOP_LENGTH,
                              x_axis="time", y_axis="mel", ax=ax)
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def build_tabular_dataset() -> pd.DataFrame:
    """Walk DATA_DIR and extract tabular features for every .wav file."""
    rows = []
    for genre in GENRES:
        genre_dir = os.path.join(DATA_DIR, genre)
        if not os.path.isdir(genre_dir):
            print(f"[WARN] Missing genre directory: {genre_dir}")
            continue
        files = [f for f in os.listdir(genre_dir) if f.endswith(".wav")]
        for fname in tqdm(files, desc=f"[tabular] {genre:<12}", leave=False):
            fpath = os.path.join(genre_dir, fname)
            try:
                feats = extract_tabular_features(fpath)
                feats["genre"] = genre
                feats["filename"] = fname
                rows.append(feats)
            except Exception as e:
                print(f"  [ERROR] {fpath}: {e}")
    return pd.DataFrame(rows)


def build_spectrogram_dataset() -> None:
    """Walk DATA_DIR and save a mel-spectrogram PNG for every .wav file."""
    os.makedirs(SPECTROGRAM_DIR, exist_ok=True)
    for genre in GENRES:
        genre_dir = os.path.join(DATA_DIR, genre)
        out_genre_dir = os.path.join(SPECTROGRAM_DIR, genre)
        os.makedirs(out_genre_dir, exist_ok=True)
        if not os.path.isdir(genre_dir):
            continue
        files = [f for f in os.listdir(genre_dir) if f.endswith(".wav")]
        for fname in tqdm(files, desc=f"[spectrogram] {genre:<12}", leave=False):
            fpath  = os.path.join(genre_dir, fname)
            out_p  = os.path.join(out_genre_dir, fname.replace(".wav", ".png"))
            if os.path.exists(out_p):          # skip already processed
                continue
            try:
                save_spectrogram_image(fpath, out_p)
            except Exception as e:
                print(f"  [ERROR] {fpath}: {e}")


# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  GTZAN Feature Extraction")
    print("=" * 60)

    if not os.path.isdir(DATA_DIR):
        print(f"\n[ERROR] DATA_DIR not found: {DATA_DIR}")
        print("  Please download GTZAN from Kaggle and place it at data/genres_original/")
        raise SystemExit(1)

    # 1. Tabular features
    print("\n[1/2] Extracting tabular features (MFCCs + others) …")
    df = build_tabular_dataset()
    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"  ✓ Saved {len(df)} rows → {OUTPUT_CSV}")
    print(f"  Genres found: {df['genre'].value_counts().to_dict()}")

    # 2. Spectrogram images
    print("\n[2/2] Generating mel-spectrogram images …")
    build_spectrogram_dataset()
    print(f"  ✓ Spectrograms saved → {SPECTROGRAM_DIR}/")

    print("\n✅ Preprocessing complete.")
