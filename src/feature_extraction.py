"""
Feature Extraction Module
Extracts MFCCs and other audio features from WAV files using Librosa.
"""

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
SAMPLE_RATE   = 22050
DURATION      = 30        # seconds per clip
N_MFCC        = 40        # number of MFCC coefficients
N_MELS        = 128       # mel bands for spectrogram
HOP_LENGTH    = 512
N_FFT         = 2048

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]


# ─────────────────────────────────────────────
# 1. Tabular Feature Extraction (for ML models)
# ─────────────────────────────────────────────
def extract_features(file_path: str) -> dict:
    """
    Extracts a rich set of audio features from a single audio file.

    Returns a flat dictionary of numerical features:
      - MFCCs (mean & std for each coefficient)
      - Chroma features
      - Spectral features (centroid, bandwidth, rolloff, contrast)
      - Zero-crossing rate
      - RMS energy
      - Tempo
    """
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)

    features = {}

    # --- MFCCs ---
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                  n_fft=N_FFT, hop_length=HOP_LENGTH)
    for i in range(N_MFCC):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i+1}_std"]  = float(np.std(mfccs[i]))

    # --- Chroma ---
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["chroma_mean"] = float(np.mean(chroma))
    features["chroma_std"]  = float(np.std(chroma))

    # --- Spectral Centroid ---
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_centroid_mean"] = float(np.mean(spec_centroid))
    features["spectral_centroid_std"]  = float(np.std(spec_centroid))

    # --- Spectral Bandwidth ---
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_bandwidth_mean"] = float(np.mean(spec_bw))
    features["spectral_bandwidth_std"]  = float(np.std(spec_bw))

    # --- Spectral Rolloff ---
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_rolloff_mean"] = float(np.mean(rolloff))
    features["spectral_rolloff_std"]  = float(np.std(rolloff))

    # --- Spectral Contrast ---
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_contrast_mean"] = float(np.mean(contrast))
    features["spectral_contrast_std"]  = float(np.std(contrast))

    # --- Zero-Crossing Rate ---
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"]  = float(np.std(zcr))

    # --- RMS Energy ---
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"]  = float(np.std(rms))

    # --- Tempo ---
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP_LENGTH)
    features["tempo"] = float(tempo)

    return features


def build_dataset(data_dir: str, output_csv: str = "data/features.csv") -> pd.DataFrame:
    """
    Walks through GTZAN directory structure and extracts features for all audio files.

    Expected structure:
        data_dir/
          blues/
            blues.00000.wav
            ...
          classical/
            ...
    """
    records = []
    data_path = Path(data_dir)

    for genre in GENRES:
        genre_path = data_path / genre
        if not genre_path.exists():
            print(f"[WARNING] Genre folder not found: {genre_path}")
            continue

        wav_files = list(genre_path.glob("*.wav"))
        print(f"Processing {genre}: {len(wav_files)} files")

        for wav_file in tqdm(wav_files, desc=genre, leave=False):
            try:
                feats = extract_features(str(wav_file))
                feats["genre"] = genre
                feats["filename"] = wav_file.name
                records.append(feats)
            except Exception as e:
                print(f"  [SKIP] {wav_file.name}: {e}")

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"\nDataset saved → {output_csv}  ({len(df)} rows, {len(df.columns)} columns)")
    return df


# ─────────────────────────────────────────────
# 2. Mel-Spectrogram Image Generation (for CNN)
# ─────────────────────────────────────────────
def save_mel_spectrogram(file_path: str, output_path: str, dpi: int = 100) -> None:
    """
    Generates a mel-spectrogram image from an audio file and saves it as a PNG.
    Images are saved without axes/labels — clean input for a CNN.
    """
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                          n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(4, 4))
    librosa.display.specshow(mel_db, sr=sr, hop_length=HOP_LENGTH,
                             x_axis=None, y_axis=None, ax=ax, cmap="magma")
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def generate_spectrograms(data_dir: str, output_dir: str = "data/spectrograms") -> None:
    """
    Generates mel-spectrogram PNG images for all GTZAN audio files.

    Output structure mirrors the input:
        output_dir/
          blues/
            blues.00000.png
    """
    data_path   = Path(data_dir)
    output_path = Path(output_dir)

    for genre in GENRES:
        genre_src = data_path / genre
        genre_dst = output_path / genre
        genre_dst.mkdir(parents=True, exist_ok=True)

        if not genre_src.exists():
            continue

        wav_files = list(genre_src.glob("*.wav"))
        print(f"Generating spectrograms for {genre}: {len(wav_files)} files")

        for wav_file in tqdm(wav_files, desc=genre, leave=False):
            out_file = genre_dst / (wav_file.stem + ".png")
            if out_file.exists():
                continue
            try:
                save_mel_spectrogram(str(wav_file), str(out_file))
            except Exception as e:
                print(f"  [SKIP] {wav_file.name}: {e}")

    print(f"\nSpectrograms saved → {output_dir}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GTZAN Feature Extraction")
    parser.add_argument("--data_dir",    default="data/genres_original",
                        help="Path to GTZAN root folder")
    parser.add_argument("--mode",        choices=["tabular", "images", "both"],
                        default="both",  help="Extraction mode")
    parser.add_argument("--output_csv",  default="data/features.csv")
    parser.add_argument("--spec_dir",    default="data/spectrograms")
    args = parser.parse_args()

    if args.mode in ("tabular", "both"):
        print("=== Tabular Feature Extraction ===")
        build_dataset(args.data_dir, args.output_csv)

    if args.mode in ("images", "both"):
        print("\n=== Mel-Spectrogram Generation ===")
        generate_spectrograms(args.data_dir, args.spec_dir)
