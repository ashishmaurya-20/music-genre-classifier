"""
train_ml.py  —  Trains SVM, Random Forest, Gradient Boosting on MFCC features
Usage: python src/train_ml.py --features data/features.csv
"""
import os, argparse, joblib
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm             import SVC
from sklearn.metrics         import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline        import Pipeline

GENRES = ["blues","classical","country","disco","hiphop","jazz","metal","pop","reggae","rock"]
RESULTS_DIR = "results"
MODELS_DIR  = "models"


def load_features(csv_path):
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} samples, {len(df.columns)} columns")
    X = df.drop(columns=["filename","genre"], errors="ignore").values.astype(np.float32)
    le = LabelEncoder(); le.fit(GENRES)
    y = le.transform(df["genre"].values)
    feature_names = [c for c in df.columns if c not in ("filename","genre")]
    return X, y, le, feature_names


def build_models():
    return {
        "random_forest": Pipeline([("sc", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))]),
        "svm":           Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42))]),
        "gradient_boost":Pipeline([("sc", StandardScaler()), ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42))]),
    }


def plot_cm(y_true, y_pred, class_names, name, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(16,6))
    fig.suptitle(f"Confusion Matrix — {name}", fontsize=14, fontweight="bold")
    for ax, data, title, fmt in zip(axes, [cm, cm.astype(float)/cm.sum(axis=1,keepdims=True)], ["Counts","Normalized"], ["d",".2f"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"cm_{name}.png"), dpi=150); plt.close()


def plot_cv(cv_results, out_dir):
    names = list(cv_results.keys())
    means = [cv_results[m]["mean"] for m in names]
    stds  = [cv_results[m]["std"]  for m in names]
    fig, ax = plt.subplots(figsize=(8,5))
    bars = ax.bar(names, means, yerr=stds, capsize=6, color=["#4C72B0","#DD8452","#55A868"], edgecolor="black", alpha=0.85)
    ax.set_ylim(0,1); ax.set_ylabel("CV Accuracy"); ax.set_title("5-Fold Cross-Validation Accuracy")
    for bar, m in zip(bars, means):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f"{m:.3f}", ha="center", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,"cv_comparison.png"), dpi=150); plt.close()


def train(features_csv, selected_model="all"):
    os.makedirs(RESULTS_DIR, exist_ok=True); os.makedirs(MODELS_DIR, exist_ok=True)
    print("\n" + "="*55 + "\n  Music Genre Classification — ML Training\n" + "="*55)
    X, y, le, feature_names = load_features(features_csv)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    models = build_models()
    if selected_model != "all": models = {selected_model: models[selected_model]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    print("\n[ Cross-Validation ]")
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_results[name] = {"mean": scores.mean(), "std": scores.std()}
        print(f"  {name:20s}: {scores.mean():.4f} ± {scores.std():.4f}")
    plot_cv(cv_results, RESULTS_DIR)
    print("\n[ Final Training + Evaluation ]")
    best_acc, best_name, best_model = 0, None, None
    summary = []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="weighted")
        print(f"\n  {name}:  Acc={acc:.4f}  F1={f1:.4f}")
        print(classification_report(y_test, y_pred, target_names=list(le.classes_)))
        plot_cm(y_test, y_pred, list(le.classes_), name, RESULTS_DIR)
        summary.append({"model": name, "test_accuracy": acc, "weighted_f1": f1, "cv_mean": cv_results[name]["mean"]})
        if acc > best_acc: best_acc, best_name, best_model = acc, name, pipe
    joblib.dump(best_model, os.path.join(MODELS_DIR,"best_ml_model.pkl"))
    joblib.dump(le,         os.path.join(MODELS_DIR,"label_encoder.pkl"))
    pd.DataFrame(summary).to_csv(os.path.join(RESULTS_DIR,"ml_summary.csv"), index=False)
    print(f"\n  Best: {best_name} | Accuracy: {best_acc:.4f}\n  Models saved to {MODELS_DIR}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--model", default="all", choices=["all","random_forest","svm","gradient_boost"])
    args = parser.parse_args()
    train(args.features, args.model)

if __name__ == "__main__":
    main()
