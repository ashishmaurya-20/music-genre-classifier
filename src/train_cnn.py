"""
train_cnn.py
============
Train a CNN on mel-spectrogram images from the GTZAN dataset.

Architecture options:
  - "custom"    : lightweight CNN built from scratch
  - "transfer"  : MobileNetV2 with fine-tuning (recommended)

Outputs:
  - models/cnn_best.keras
  - results/confusion_matrix_cnn.png
  - results/training_history_cnn.png
  - results/sample_spectrograms.png

Usage:
    python src/train_cnn.py
    python src/train_cnn.py --arch transfer
"""

import os, sys, warnings, argparse
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2

# ─── CONFIG ──────────────────────────────────────────────────────────────────
SPEC_DIR    = "data/spectrograms"
MODEL_DIR   = "models"
RESULTS_DIR = "results"
IMG_SIZE    = (128, 128)          # resize spectrograms to this
BATCH_SIZE  = 32
EPOCHS      = 60
TEST_SPLIT  = 0.2
VAL_SPLIT   = 0.15
RANDOM_SEED = 42

GENRES = [
    "blues", "classical", "country", "disco",
    "hiphop", "jazz", "metal", "pop", "reggae", "rock"
]
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ════════════════════════════════════════════════════════════
# Data Loaders
# ════════════════════════════════════════════════════════════
def build_data_generators():
    """
    Use Keras ImageDataGenerator with augmentation for training,
    and no augmentation for validation/test.
    """
    # Training augmentation — small jitter helps generalization
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=VAL_SPLIT,
        rotation_range=5,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.05,
        horizontal_flip=False,    # spectrograms are time-ordered; no h-flip
    )

    val_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=VAL_SPLIT,
    )

    train_gen = train_aug.flow_from_directory(
        SPEC_DIR,
        target_size=IMG_SIZE,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=RANDOM_SEED,
    )

    val_gen = val_aug.flow_from_directory(
        SPEC_DIR,
        target_size=IMG_SIZE,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=RANDOM_SEED,
    )

    return train_gen, val_gen


# ════════════════════════════════════════════════════════════
# Model Architectures
# ════════════════════════════════════════════════════════════
def build_custom_cnn(num_classes: int) -> keras.Model:
    """
    Lightweight CNN built from scratch.
    Good for learning; ~85% accuracy on GTZAN.
    """
    model = keras.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),

        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Block 4
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Classifier head
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="Custom_CNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_transfer_cnn(num_classes: int) -> keras.Model:
    """
    MobileNetV2 with transfer learning + fine-tuning.
    Achieves ~90%+ accuracy on GTZAN.
    """
    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    # Freeze base initially
    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="MobileNetV2_Transfer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base


# ════════════════════════════════════════════════════════════
# Plotting helpers
# ════════════════════════════════════════════════════════════
def plot_history(history, title, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history.history[metric],       label="Train")
        ax.plot(history.history[f"val_{metric}"], label="Val")
        ax.set_title(metric.capitalize(), fontweight="bold")
        ax.set_xlabel("Epoch"); ax.legend()
    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved → {save_path}")


def plot_confusion(cm, classes, title, save_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved → {save_path}")


def visualize_samples(gen, save_path, n=10):
    """Save a grid of sample spectrogram images from the data generator."""
    X_batch, y_batch = next(gen)
    class_names = list(gen.class_indices.keys())
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for i, ax in enumerate(axes.flat):
        if i >= len(X_batch): break
        ax.imshow(X_batch[i])
        label_idx = np.argmax(y_batch[i])
        ax.set_title(class_names[label_idx], fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Sample Mel-Spectrograms per Genre", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved → {save_path}")


# ─── MAIN ────────────────────────────────────────────────────────────────────
def main(arch: str = "custom"):
    print("=" * 55)
    print(f"  CNN Training  (architecture: {arch})")
    print("=" * 55)

    if not os.path.isdir(SPEC_DIR):
        print(f"\n[ERROR] Spectrogram dir not found: {SPEC_DIR}")
        print("  Run `python src/preprocess.py` first.")
        raise SystemExit(1)

    # ── Data generators ──────────────────────────────────────
    print("\n[1/4] Loading data generators …")
    train_gen, val_gen = build_data_generators()
    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Train batches: {len(train_gen)} | Val batches: {len(val_gen)}")

    # ── Sample grid ──────────────────────────────────────────
    visualize_samples(train_gen, f"{RESULTS_DIR}/sample_spectrograms.png")

    # ── Build model ───────────────────────────────────────────
    print(f"\n[2/4] Building model ({arch}) …")
    fine_tune_base = None
    if arch == "transfer":
        model, fine_tune_base = build_transfer_cnn(num_classes)
    else:
        model = build_custom_cnn(num_classes)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=f"{MODEL_DIR}/cnn_best.keras",
            monitor="val_accuracy", save_best_only=True
        ),
    ]

    # ── Train (phase 1) ───────────────────────────────────────
    print(f"\n[3/4] Training (phase 1) …")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    plot_history(history, f"CNN ({arch}) — Training Phase 1",
                 f"{RESULTS_DIR}/training_history_cnn_phase1.png")

    # ── Fine-tune transfer model ───────────────────────────────
    if fine_tune_base is not None:
        print("\n  Fine-tuning top layers of MobileNetV2 …")
        fine_tune_base.trainable = True
        # Freeze all layers except the last 30
        for layer in fine_tune_base.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        history2 = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=20,
            callbacks=callbacks,
            verbose=1
        )
        plot_history(history2, "MobileNetV2 — Fine-Tuning Phase",
                     f"{RESULTS_DIR}/training_history_cnn_phase2.png")

    # ── Evaluate ─────────────────────────────────────────────
    print("\n[4/4] Evaluating on validation set …")
    val_gen.reset()
    loss, acc = model.evaluate(val_gen, verbose=0)
    print(f"  Val Accuracy : {acc*100:.2f}%")

    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, class_names,
                   f"CNN ({arch}) — Confusion Matrix",
                   f"{RESULTS_DIR}/confusion_matrix_cnn.png")

    # ── Save final model ─────────────────────────────────────
    model.save(f"{MODEL_DIR}/cnn_final.keras")
    print(f"  ✓ Final model → {MODEL_DIR}/cnn_final.keras")

    print("\n✅ CNN training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["custom", "transfer"],
                        default="custom",
                        help="CNN architecture to use")
    args = parser.parse_args()
    main(args.arch)
