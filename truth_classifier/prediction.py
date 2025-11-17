# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 19:58:23 2025

@author: DELL
"""

import joblib
import numpy as np

from .preprocessing import make_full_text

MODEL_PATH = "truth_classifier/model.pkl"


def _compute_probability(model, text):
    """
    Return a probability-like score for the positive class.
    - If model has predict_proba (e.g., LogisticRegression), use it directly.
    - Else, if it has decision_function (e.g., LinearSVC), apply a sigmoid to the score.
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0, 1]
        return float(proba)

    if hasattr(model, "decision_function"):
        scores = model.decision_function([text])
        # For binary classification, scores is shape (1,) or (1,2)
        if scores.ndim > 1 and scores.shape[1] > 1:
            score = scores[0, 1]
        else:
            score = scores[0]
        # Map to (0,1) via logistic sigmoid
        proba = 1.0 / (1.0 + np.exp(-score))
        return float(proba)

    # Fallback: no probability information available
    return 0.5


def predict(statement_json, model_path=MODEL_PATH):
    """
    Predict binary truthfulness for a single statement JSON.
    Returns:
    {
      "prediction": bool,
      "probability": float
    }
    """
    model = joblib.load(model_path)

    full_text = make_full_text(statement_json)

    prob_pos = _compute_probability(model, full_text)
    label = bool(model.predict([full_text])[0])

    return {"prediction": label, "probability": prob_pos}
