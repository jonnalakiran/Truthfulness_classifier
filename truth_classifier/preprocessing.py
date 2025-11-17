# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 19:56:46 2025

@author: DELL
"""

import pandas as pd

# Columns used to build the full text representation
TEXT_COLS = [
    "statement",
    "subjects",
    "speaker_name",
    "speaker_job",
    "speaker_state",
    "speaker_affiliation",
    "statement_context",
]

# Map original labels (string) -> binary (1 = more truthful, 0 = less truthful)
LABEL_MAP = {
    "true": 1,
    "mostly-true": 1,
    "half-true": 0,
    "barely-true": 0,
    "false": 0,
    "extremely-false": 0,
}

def make_full_text(row_or_dict):
    """
    Build a single text string from all relevant fields.
    Works with both pandas Series (row) and plain dict.
    """
    parts = []
    for col in TEXT_COLS:
        # handle both DataFrame row (Series) and dict input
        if isinstance(row_or_dict, dict):
            val = row_or_dict.get(col, "")
        else:
            val = row_or_dict.get(col, "") if col in row_or_dict.index else ""

        if isinstance(val, str):
            parts.append(val)
    return " ".join(parts).strip()


def create_binary_label(df, label_col="Label", new_col="binary"):
    """
    Convert the multi-class 'Label' column to a binary label column:
    1 = true / mostly-true
    0 = half-true / barely-true / false / extremely-false
    """
    if label_col not in df.columns:
        raise KeyError(f"Expected label column '{label_col}' not found in DataFrame.")

    df[new_col] = (
        df[label_col]
        .astype(str)
        .str.lower()
        .map(LABEL_MAP)
    )
    return df


def load_and_prepare(csv_path):
    """
    Load the CSV, create binary label, and build a full_text column
    used by the ML model.
    """
    df = pd.read_csv(csv_path)

    # create binary label
    df = create_binary_label(df, label_col="Label", new_col="binary")

    # build full text for each row
    df["full_text"] = df.apply(make_full_text, axis=1)

    return df
