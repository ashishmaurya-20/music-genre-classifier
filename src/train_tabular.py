"""
train_tabular.py
================
Train and evaluate two tabular models on MFCC features:
  1. Random Forest (scikit-learn)
  2. Multi-Layer Perceptron / Dense Neural Network (Keras)

Outputs:
  - models/rf_model.joblib
  - models/mlp_model.keras
  - results/confusion_matrix_rf.png
  - results/confusion_matrix_mlp.png
  - results/training_history_mlp.png

Usage:
    python src/train_tabular.py
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection  import train_test_split, StratifiedKFold
from sklearn.preprocessing    import LabelEncoder, StandardScaler
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (classification_report,
                                       confusion_matrix,
                                       accuracy_score)
from sklearn.pipeline         import Pipeline

import tensorflow as tf
import keras
from keras import layers

# ─── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH    = "data/features.csv"
MODEL_DIR   = "models"
RESULTS_DIR = "results"
RANDOM_SEED = 42
TEST_SIZE   = 0.2
EPOCHS      = 100
BATCH_SIZE  = 32

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_data():
    """Load features CSV and return X (features), y (encoded labels)."""
    df = pd.read_csv(CSV_PATH)
    drop_cols = ["genre", "filename"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values.astype(np.float32)
    le = LabelEncoder()
    y  = le.fit_transform(df["genre"])
    return X, y, le, feature_cols


def plot_confusion_matrix(cm, classes, title, save_path):
    """Save a nicely formatted confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved → {save_path}")


# ════════════════════════════════════════════════════════════
# 1. RANDOM FOREST
# ════════════════════════════════════════════════════════════
def train_random_forest(X_train, X_test, y_train, y_test, le):
    print("\n──────────────────────────────────────")
    print("  [1/2] Random Forest Classifier")
    print("──────────────────────────────────────")

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Test Accuracy : {acc*100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, le.classes_,
                          "Random Forest — Confusion Matrix",
                          f"{RESULTS_DIR}/confusion_matrix_rf.png")

    # Feature importances (top 20)
    fi = pd.Series(rf.feature_importances_, index=feature_cols)
    fi_top = fi.nlargest(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    fi_top.sort_values().plot(kind="barh", color="steelblue", ax=ax)
    ax.set_title("Top 20 Feature Importances (Random Forest)", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/feature_importances_rf.png", dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved → {RESULTS_DIR}/feature_importances_rf.png")

    # Save model
    joblib.dump(rf, f"{MODEL_DIR}/rf_model.joblib")
    print(f"  ✓ Model saved → {MODEL_DIR}/rf_model.joblib")

    return rf


# ════════════════════════════════════════════════════════════
# 2. MLP (Dense Neural Network)
# ════════════════════════════════════════════════════════════
def build_mlp(input_dim: int, num_classes: int) -> keras.Model:
    """Build a multi-layer perceptron for tabular classification."""
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation="softmax"),
    ], name="MLP_Genre_Classifier")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_mlp(X_train, X_test, y_train, y_test, le):
    print("\n──────────────────────────────────────")
    print("  [2/2] MLP Neural Network (Keras)")
    print("──────────────────────────────────────")

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    joblib.dump(scaler, f"{MODEL_DIR}/mlp_scaler.joblib")

    num_classes = len(le.classes_)
    model = build_mlp(X_train_s.shape[1], num_classes)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=f"{MODEL_DIR}/mlp_best.h5",
            monitor="val_accuracy", save_best_only=True
        ),
    ]

    history = model.fit(
        X_train_s, y_train,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    loss, acc = model.evaluate(X_test_s, y_test, verbose=0)
    print(f"\n  Test Accuracy : {acc*100:.2f}%")
    y_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, le.classes_,
                          "MLP Neural Net — Confusion Matrix",
                          f"{RESULTS_DIR}/confusion_matrix_mlp.png")

    # Training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],   label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(history.history["loss"],   label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].legend()

    plt.suptitle("MLP Training History", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/training_history_mlp.png", dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved → {RESULTS_DIR}/training_history_mlp.png")

    # Save final model
    model.save(f"{MODEL_DIR}/mlp_model.h5")
    print(f"  ✓ Model saved → {MODEL_DIR}/mlp_model.keras")

    return model


# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Tabular Model Training  (RF + MLP)")
    print("=" * 55)

    if not os.path.exists(CSV_PATH):
        print(f"\n[ERROR] {CSV_PATH} not found.")
        print("  Run `python src/preprocess.py` first.")
        raise SystemExit(1)

    X, y, le, feature_cols = load_data()
    print(f"\n  Dataset : {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Classes : {list(le.classes_)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train   : {len(X_train)} | Test : {len(X_test)}")

    train_random_forest(X_train, X_test, y_train, y_test, le)
    train_mlp(X_train, X_test, y_train, y_test, le)

    print("\n✅ Training complete. Check results/ for plots.")
