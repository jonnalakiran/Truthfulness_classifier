# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 19:57:42 2025

@author: DELL
"""

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC

from .preprocessing import load_and_prepare


def train(
    csv_path="data/data.csv",
    model_path="truth_classifier/model.pkl",
    results_path="eda/train_results.csv",
):
    """
    Train and compare multiple classifiers on the truthfulness dataset.

    Models:
        - LogisticRegression
        - LinearSVC
        - SGDClassifier

    All use the same TF-IDF text representation. We compare them on the
    held-out test set using:
        - Accuracy
        - Macro F1 (balanced performance)
        - F1 of the positive class (1 = more truthful)

    The best model by macro F1 is saved to `model_path`.
    All model scores are saved to `results_path`.
    Misclassified examples for the best model are saved to
    `eda/misclassified_examples.csv`.
    """
    print("[TRAIN] Loading and preparing data...")
    df = load_and_prepare(csv_path)  # adds 'binary' and 'full_text'

    X = df["full_text"]
    y = df["binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    test_indices = X_test.index

    # ---- Define models ----
    classifiers = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=0.5
        ),
        "LinearSVC": LinearSVC(
            C=1.0, class_weight="balanced"
        ),
        "SGDClassifier": SGDClassifier(
            loss="hinge",
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
    }

    # Common TF-IDF configuration
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=5,
    )

    results = []
    best_model = None
    best_model_name = None
    best_macro_f1 = -1.0
    best_pred = None

    print("[TRAIN] Training and evaluating models...")
    for name, clf in classifiers.items():
        print(f"\n[TRAIN] Fitting model: {name}")
        pipe = Pipeline([
            ("tfidf", tfidf),
            ("clf", clf),
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_pos = f1_score(y_test, y_pred, pos_label=1)

        print(f"--- Results for {name} ---")
        print(classification_report(y_test, y_pred))
        print(
            f"[METRICS] {name} | "
            f"Accuracy: {acc:.4f}, Macro F1: {f1_macro:.4f}, F1 (class=1): {f1_pos:.4f}"
        )

        results.append({
            "model": name,
            "accuracy": acc,
            "macro_f1": f1_macro,
            "f1_positive": f1_pos,
        })

        # Select best by macro F1
        if f1_macro > best_macro_f1:
            best_macro_f1 = f1_macro
            best_model = pipe
            best_model_name = name
            best_pred = y_pred

    # ---- Save model comparison results ----
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(results_path, index=False)
    print(f"\n[TRAIN] Saved model comparison results to: {results_path}")
    print(results_df)

    # ---- Error analysis: misclassified examples for best model ----
    if best_model is not None and best_pred is not None:
        print(f"\n[TRAIN] Best model by macro F1: {best_model_name}")
        mis_path = os.path.join("eda", "misclassified_examples.csv")
        os.makedirs("eda", exist_ok=True)

        df_test = df.loc[test_indices].copy()
        df_test["y_true"] = y_test.values
        df_test["y_pred"] = best_pred

        mis = df_test[df_test["y_true"] != df_test["y_pred"]]
        mis.to_csv(mis_path, index=False)
        print(f"[TRAIN] Saved misclassified examples to: {mis_path}")

        # ---- Save the best model ----
        joblib.dump(best_model, model_path)
        print(f"[TRAIN] Saved best model ({best_model_name}) to: {model_path}")

    else:
        print("[WARN] No best model found; not saving model or misclassified examples.")

    return {
        "best_model": best_model_name,
        "best_macro_f1": best_macro_f1,
        "results_csv": results_path,
        "model_path": model_path,
    }
