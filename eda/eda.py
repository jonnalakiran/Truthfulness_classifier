# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 20:57:53 2025

@author: DELL
"""
import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- CONFIG ----------

DATA_PATH = "data/data.csv"         # relative to project root
OUTPUT_DIR = "eda/plots"            # all PNGs will go here
TRAIN_RESULTS_CSV = "eda/train_results.csv"

LABEL_MAP = {
    "true": 1,
    "mostly-true": 1,
    "half-true": 0,
    "barely-true": 0,
    "false": 0,
    "extremely-false": 0,
}


# ---------- SETUP ----------

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[INFO] Saving plots to: {os.path.abspath(OUTPUT_DIR)}")


def load_data():
    print(f"[INFO] Loading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print("[INFO] Data loaded.")
    print(f"[INFO] Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("[INFO] Columns:", list(df.columns))
    print("\n[INFO] Head:")
    print(df.head(3))
    print("\n[INFO] Missing values per column:")
    print(df.isna().sum())
    return df


# ---------- EDA FEATURE ENGINEERING ----------

def add_engineered_features(df):
    # Lowercased label & binary mapping
    if "Label" in df.columns:
        df["label_lower"] = df["Label"].astype(str).str.lower()
        df["binary_label"] = df["label_lower"].map(LABEL_MAP)
        print("\n[INFO] Binary label mapping (1=True, 0=False) created as 'binary_label'.")
        print(df["binary_label"].value_counts(dropna=False))
    else:
        print("[WARN] Column 'Label' not found. Skipping binary mapping.")

    # Statement length (characters)
    if "statement" in df.columns:
        df["statement_len"] = df["statement"].astype(str).str.len()
        print("\n[INFO] Added 'statement_len' (character length of statements).")
    else:
        print("[WARN] Column 'statement' not found. Skipping text length features.")

    # Subject count
    if "subjects" in df.columns:
        df["subjects_list"] = df["subjects"].astype(str).str.split("$")
        df["subjects_count"] = df["subjects_list"].apply(len)
        print("\n[INFO] Added 'subjects_list' and 'subjects_count'.")
    else:
        print("[WARN] Column 'subjects' not found. Skipping subject-based features.")

    return df


# ---------- STANDARD PLOTS ----------

def plot_label_distribution(df):
    if "Label" not in df.columns:
        print("[WARN] 'Label' column not found. Skipping label distribution.")
        return

    plt.figure(figsize=(8, 4))
    sns.countplot(y=df["Label"])
    plt.title("Truthfulness Label Distribution")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "label_distribution.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[PLOT] Saved: {out_path}")

    if "binary_label" in df.columns:
        plt.figure(figsize=(5, 4))
        sns.countplot(x=df["binary_label"])
        plt.title("Binary Label Distribution (1=True, 0=False)")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "binary_label_distribution.png")
        plt.savefig(out_path)
        plt.close()
        print(f"[PLOT] Saved: {out_path}")


def plot_statement_length(df):
    if "statement_len" not in df.columns:
        print("[WARN] 'statement_len' not found. Skipping length plots.")
        return

    # Histogram of statement lengths
    plt.figure(figsize=(8, 4))
    sns.histplot(df["statement_len"], bins=50)
    plt.title("Statement Length Distribution (characters)")
    plt.xlabel("Length")
    plt.ylabel("Count")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "statement_length_hist.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[PLOT] Saved: {out_path}")

    # Boxplot by original label
    if "Label" in df.columns:
        plt.figure(figsize=(10, 4))
        sns.boxplot(data=df, x="Label", y="statement_len")
        plt.title("Statement Length by Truthfulness Label")
        plt.xlabel("Label")
        plt.ylabel("Length")
        plt.xticks(rotation=45)
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "statement_length_by_label_box.png")
        plt.savefig(out_path)
        plt.close()
        print(f"[PLOT] Saved: {out_path}")


def plot_subjects_analysis(df):
    if "subjects_count" not in df.columns or "subjects_list" not in df.columns:
        print("[WARN] Subject-related columns not found. Skipping subjects analysis.")
        return

    # Histogram: number of subjects per statement
    plt.figure(figsize=(6, 4))
    sns.histplot(df["subjects_count"], bins=range(1, df["subjects_count"].max() + 2))
    plt.title("Number of Subjects per Statement")
    plt.xlabel("Number of Subjects")
    plt.ylabel("Count")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "subjects_count_hist.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[PLOT] Saved: {out_path}")

    # Top 20 subjects overall
    all_subjects = [s.strip() for sublist in df["subjects_list"] for s in sublist if s.strip()]
    subj_counts = Counter(all_subjects)
    top_subjects = subj_counts.most_common(20)

    if top_subjects:
        subjects, counts = zip(*top_subjects)
        plt.figure(figsize=(10, 6))
        plt.barh(subjects, counts)
        plt.gca().invert_yaxis()
        plt.title("Top 20 Subjects")
        plt.xlabel("Count")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "top_subjects.png")
        plt.savefig(out_path)
        plt.close()
        print(f"[PLOT] Saved: {out_path}")

        print("\n[INFO] Top 10 subjects:")
        for s, c in top_subjects[:10]:
            print(f"  {s}: {c}")
    else:
        print("[WARN] No subjects found to plot.")


def plot_speaker_analysis(df):
    # Top speakers
    if "speaker_name" in df.columns:
        speaker_counts = df["speaker_name"].value_counts().head(20)
        plt.figure(figsize=(10, 6))
        plt.barh(speaker_counts.index, speaker_counts.values)
        plt.gca().invert_yaxis()
        plt.title("Top 20 Speakers by Number of Statements")
        plt.xlabel("Count")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "top_speakers.png")
        plt.savefig(out_path)
        plt.close()
        print(f"[PLOT] Saved: {out_path}")
    else:
        print("[WARN] 'speaker_name' not found. Skipping top speakers plot.")

    # Speaker affiliation distribution
    if "speaker_affiliation" in df.columns:
        aff_counts = df["speaker_affiliation"].value_counts().head(20)
        plt.figure(figsize=(10, 6))
        plt.barh(aff_counts.index, aff_counts.values)
        plt.gca().invert_yaxis()
        plt.title("Speaker Affiliation Distribution (Top 20)")
        plt.xlabel("Count")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "speaker_affiliation_distribution.png")
        plt.savefig(out_path)
        plt.close()
        print(f"[PLOT] Saved: {out_path}")
    else:
        print("[WARN] 'speaker_affiliation' not found. Skipping affiliation distribution.")

    # Truth rate by affiliation
    if "speaker_affiliation" in df.columns and "binary_label" in df.columns:
        truth_by_aff = (
            df.dropna(subset=["binary_label"])
              .groupby("speaker_affiliation")["binary_label"]
              .mean()
              .sort_values(ascending=False)
              .head(20)
        )
        plt.figure(figsize=(10, 6))
        plt.barh(truth_by_aff.index, truth_by_aff.values)
        plt.gca().invert_yaxis()
        plt.title("Average Truth Rate by Affiliation (Top 20)")
        plt.xlabel("Mean binary_label (1=True)")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "truth_rate_by_affiliation.png")
        plt.savefig(out_path)
        plt.close()
        print(f"[PLOT] Saved: {out_path}")

        print("\n[INFO] Top 10 affiliations by truth rate:")
        print(truth_by_aff.head(10))
    else:
        print("[WARN] Cannot compute truth rate by affiliation (missing columns).")


def plot_context_analysis(df):
    if "statement_context" not in df.columns:
        print("[WARN] 'statement_context' not found. Skipping context analysis.")
        return

    ctx_counts = df["statement_context"].value_counts().head(15)
    plt.figure(figsize=(10, 6))
    plt.barh(ctx_counts.index, ctx_counts.values)
    plt.gca().invert_yaxis()
    plt.title("Top 15 Statement Contexts")
    plt.xlabel("Count")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "statement_context_top15.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[PLOT] Saved: {out_path}")

    print("\n[INFO] Top 10 contexts:")
    print(ctx_counts.head(10))


# ---------- MODEL COMPARISON PLOTS ----------

def plot_model_comparison():
    if not os.path.exists(TRAIN_RESULTS_CSV):
        print(f"[WARN] Training results file not found at {TRAIN_RESULTS_CSV}. Skipping model comparison plots.")
        return

    print(f"[INFO] Loading training results from: {TRAIN_RESULTS_CSV}")
    res_df = pd.read_csv(TRAIN_RESULTS_CSV)

    if res_df.empty:
        print("[WARN] Training results CSV is empty. Skipping plots.")
        return

    # Accuracy comparison
    plt.figure(figsize=(8, 4))
    sns.barplot(data=res_df, x="model", y="accuracy")
    plt.title("Model Comparison - Accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "model_accuracy_comparison.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[PLOT] Saved: {out_path}")

    # Macro F1 comparison
    plt.figure(figsize=(8, 4))
    sns.barplot(data=res_df, x="model", y="macro_f1")
    plt.title("Model Comparison - Macro F1")
    plt.ylim(0, 1)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "model_macro_f1_comparison.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[PLOT] Saved: {out_path}")

    print("\n[INFO] Model comparison table:")
    print(res_df)


# ---------- MAIN ----------

def main():
    print("[INFO] Starting EDA...")
    ensure_output_dir()
    print(f"[INFO] Current working directory: {os.getcwd()}")

    df = load_data()
    df = add_engineered_features(df)

    plot_label_distribution(df)
    plot_statement_length(df)
    plot_subjects_analysis(df)
    plot_speaker_analysis(df)
    plot_context_analysis(df)
    plot_model_comparison()

    print("\n[INFO] EDA completed. Check the PNG files in:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
