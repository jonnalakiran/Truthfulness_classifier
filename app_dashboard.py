# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 11:09:23 2025

@author: DELL
"""

import os
import json
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, send_from_directory, request

from truth_classifier.prediction import predict  # <-- make sure this exists

BASE_DIR = Path(__file__).resolve().parent
EDA_DIR = BASE_DIR / "eda"
PLOTS_DIR = EDA_DIR / "plots"
TRAIN_RESULTS_PATH = EDA_DIR / "train_results.csv"
MISCLASSIFIED_PATH = EDA_DIR / "misclassified_examples.csv"

app = Flask(__name__, template_folder="templates")


def build_plot_explanations(plot_files):
    """
    Create human-readable explanations for each plot filename.
    This is heuristic based on filename patterns.
    """
    explanations = {}
    for name in plot_files:
        desc = "EDA diagnostic plot."

        lower = name.lower()
        if "label_distribution" in lower and "binary" not in lower:
            desc = (
                "Distribution of the original multi-class truth labels "
                "from the dataset. Helps to see which labels dominate."
            )
        elif "binary_label_distribution" in lower:
            desc = (
                "Distribution of the binary target (1 = truthy, 0 = non-truthy). "
                "Used to check class balance before modeling."
            )
        elif "statement_length_hist" in lower:
            desc = (
                "Histogram of statement character lengths. Shows whether very short "
                "or very long statements dominate, and helps detect odd outliers."
            )
        elif "statement_length_by_label" in lower:
            desc = (
                "Boxplot of statement length grouped by original label. Useful to see "
                "if more detailed statements tend to be more or less truthful."
            )
        elif "subjects_count_hist" in lower:
            desc = (
                "Histogram of number of subjects per statement. Helps understand how "
                "complex the typical statement is in terms of covered topics."
            )
        elif "top_subjects" in lower:
            desc = (
                "Top most frequent subjects mentioned in the dataset. Highlights "
                "dominant topics such as economy, healthcare, etc."
            )
        elif "top_speakers" in lower:
            desc = (
                "Speakers with the highest number of statements in the dataset. "
                "Important for understanding potential speaker bias."
            )
        elif "speaker_affiliation_distribution" in lower:
            desc = (
                "Distribution of political/party affiliation among speakers. "
                "Shows dataset bias toward certain parties."
            )
        elif "truth_rate_by_affiliation" in lower:
            desc = (
                "Average truth rate (binary label) for each party/affiliation. "
                "Illustrates how model labels correlate with affiliation."
            )
        elif "statement_context_top" in lower:
            desc = (
                "Most frequent statement contexts (e.g., debate, interview). "
                "Shows where most statements originate from."
            )
        elif "model_accuracy_comparison" in lower:
            desc = (
                "Bar chart comparing overall accuracy of each candidate model "
                "(LogisticRegression, LinearSVC, SGDClassifier)."
            )
        elif "model_macro_f1_comparison" in lower:
            desc = (
                "Bar chart comparing macro F1 scores of each model. Macro F1 "
                "treats both classes equally and is used for best-model selection."
            )

        explanations[name] = desc

    return explanations


@app.route("/", methods=["GET", "POST"])
def index():
    """
    Main dashboard page:
    - Overview
    - Model comparison table
    - Metrics & model-choice justification
    - Plots with explanations
    - Misclassified summary
    - Live prediction demo (JSON input -> model output)
    """
    train_results = None
    mis_summary = None

    # ----- Model results & misclassified summary -----
    if TRAIN_RESULTS_PATH.exists():
        train_results = pd.read_csv(TRAIN_RESULTS_PATH)
    if MISCLASSIFIED_PATH.exists():
        mis_df = pd.read_csv(MISCLASSIFIED_PATH)
        mis_summary = {
            "total_misclassified": int(len(mis_df)),
            "by_pair": (
                mis_df.groupby(["y_true", "y_pred"])
                .size()
                .reset_index(name="count")
                .to_dict(orient="records")
                if {"y_true", "y_pred"}.issubset(mis_df.columns)
                else []
            ),
        }

    # ----- Plot files & explanations -----
    plot_files = []
    if PLOTS_DIR.exists():
        for f in sorted(PLOTS_DIR.glob("*.png")):
            plot_files.append(f.name)
    plot_explanations = build_plot_explanations(plot_files)

    # ----- Explanatory text blocks -----
    metrics_explanation = (
        "We report three main metrics:\n"
        "• Accuracy – overall fraction of correct predictions.\n"
        "• Macro F1 – average F1 over both classes, treating truthy (1) and non-truthy (0) equally.\n"
        "  This prevents the model from over-optimizing for the majority class.\n"
        "• F1 (Positive class) – F1 score for the truthy class (1), important because we want the "
        "model to not just call everything false.\n\n"
        "Macro F1 is used for final model selection because it best reflects balanced performance "
        "in a slightly imbalanced but noisy, subjective labeling scenario."
    )

    model_choice_explanation = (
        "We focus on three linear classifiers:\n\n"
        "1. LogisticRegression – a well-understood, probabilistic linear model that works very well "
        "with high-dimensional sparse features like TF-IDF. It gives calibrated probabilities and "
        "interpretable coefficients.\n\n"
        "2. LinearSVC – a max-margin linear classifier that often performs slightly better than "
        "logistic regression on text classification tasks. It is robust and efficient for large, "
        "sparse feature spaces.\n\n"
        "3. SGDClassifier (hinge loss) – an online/iterative linear model that scales well and can be "
        "fine-tuned quickly. It serves as a strong, fast baseline.\n\n"
        "All three are linear models, which fits this challenge well because:\n"
        "• TF-IDF features are high-dimensional and sparse, where linear models shine.\n"
        "• They are fast to train and evaluate, suitable for challenge constraints.\n"
        "• Their linear coefficients can be inspected, and are compatible with the statement "
        "modification step, which relies on feature directions.\n\n"
        "More complex models (e.g., transformers) could be used, but would add significant "
        "complexity and resource usage for relatively modest gains on this kind of dataset."
    )

    tuning_comment = (
        "Further tuning is always possible, but the current pipeline already:\n"
        "• Compares multiple linear models under the same TF-IDF representation.\n"
        "• Uses class_weight='balanced' to handle mild imbalance.\n"
        "• Optimizes model choice based on macro F1, not just accuracy.\n\n"
        "Given the noisy and subjective nature of truth labels, very high accuracy (e.g., >90%) "
        "is unrealistic without external factual knowledge. Additional tuning (e.g., more "
        "hyperparameters, more complex models) is likely to yield diminishing returns unless we "
        "augment the model with richer features (transformers, external knowledge, RAG)."
    )

    # ----- Live prediction demo -----
    # default sample payload
    sample_payload_obj = {
        "statement": "The economy grew by 10% last year.",
        "subjects": "economy$finance",
        "speaker_name": "John Doe",
        "speaker_job": "Governor",
        "speaker_state": "Texas",
        "speaker_affiliation": "republican",
        "statement_context": "TV interview",
    }
    sample_payload_str = json.dumps(sample_payload_obj, indent=2)

    prediction_output = None
    prediction_error = None
    payload_text = sample_payload_str  # what we show in textarea

    if request.method == "POST":
        raw = request.form.get("payload", "").strip()
        if raw:
            payload_text = raw
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as e:
                prediction_error = f"Invalid JSON: {e}"
            else:
                try:
                    result = predict(data)
                    # Make sure it's JSON serializable for display
                    try:
                        json.dumps(result)
                        prediction_output = result
                    except TypeError:
                        prediction_output = str(result)
                except Exception as e:
                    prediction_error = f"Prediction failed: {e}"
        else:
            prediction_error = "Please provide a JSON payload."

    return render_template(
        "dashboard.html",
        train_results=train_results,
        mis_summary=mis_summary,
        plot_files=plot_files,
        plot_explanations=plot_explanations,
        metrics_explanation=metrics_explanation,
        model_choice_explanation=model_choice_explanation,
        tuning_comment=tuning_comment,
        payload_text=payload_text,
        prediction_output=prediction_output,
        prediction_error=prediction_error,
    )


@app.route("/plots/<path:filename>")
def plots(filename):
    """
    Serve plot images from eda/plots
    """
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/misclassified")
def misclassified():
    """
    Detailed misclassified table view.
    """
    if not MISCLASSIFIED_PATH.exists():
        return "No misclassified_examples.csv found.", 404

    mis_df = pd.read_csv(MISCLASSIFIED_PATH)
    html_table = mis_df.head(200).to_html(classes="table table-striped table-sm", index=False)
    return f"""
    <html>
    <head>
        <title>Misclassified Examples</title>
        <link rel="stylesheet"
              href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
    </head>
    <body class="p-4">
        <h2>Misclassified Examples (first 200 rows)</h2>
        {html_table}
        <p class="mt-3"><a href="/">Back to dashboard</a></p>
    </body>
    </html>
    """


if __name__ == "__main__":
    # Run on http://127.0.0.1:5000/
    app.run(debug=True)
