# 🎵 Music Genre Classification — GTZAN Dataset

A complete ML pipeline to classify songs into 10 genres using both:
- **Approach 1**: Tabular features (MFCCs) + Scikit-learn / Keras Dense NN
- **Approach 2**: Mel-Spectrogram images + CNN (Keras)

## 📁 Project Structure

```
music_genre_classifier/
├── data/                  # Place GTZAN dataset here
├── src/
│   ├── preprocess.py      # Feature extraction (MFCCs, spectrograms)
│   ├── train_tabular.py   # Train on MFCC tabular features
│   ├── train_cnn.py       # Train CNN on spectrogram images
│   └── predict.py         # Predict genre for a new audio file
├── models/                # Saved trained models
├── results/               # Plots, metrics, confusion matrices
├── notebooks/
│   └── EDA.ipynb
└── requirements.txt
```

## 🚀 Quick Start

1. `pip install -r requirements.txt`
2. Download GTZAN from Kaggle → extract to `data/genres_original/`
3. `python src/preprocess.py`
4. `python src/train_tabular.py` OR `python src/train_cnn.py`
5. `python src/predict.py --file song.wav --model cnn`

## 🎯 Genres
blues · classical · country · disco · hiphop · jazz · metal · pop · reggae · rock

## 📊 Expected Results
| Model | Accuracy |
|-------|----------|
| Random Forest (MFCCs) | ~80% |
| MLP Neural Net (MFCCs) | ~82% |
| CNN (Spectrograms) | ~88–92% |
