# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 19:59:09 2025

@author: DELL
"""

import copy
import joblib
import numpy as np
from .preprocessing import make_full_text, TEXT_COLS

MODEL_PATH = "truth_classifier/model.pkl"

def modify_statement(statement_json, max_changes=3, model_path=MODEL_PATH):
    model = joblib.load(model_path)

    # Original prediction
    original_pred = bool(model.predict([make_full_text(statement_json)])[0])

    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]

    vocab = vec.vocabulary_
    coef = clf.coef_[0]

    tokens = vec.build_analyzer()(statement_json["statement"])
    token_scores = [(t, coef[vocab[t]]) for t in tokens if t in vocab]

    token_scores = sorted(token_scores, key=lambda x: x[1], reverse=True)

    modified = copy.deepcopy(statement_json)

    if original_pred:  
        # Prediction=True → remove top positive words
        removed = []
        for tok, score in token_scores[:max_changes]:
            modified["statement"] = modified["statement"].replace(tok, "")
            removed.append(tok)

            new_pred = bool(model.predict([make_full_text(modified)])[0])
            if new_pred != original_pred:
                return {
                    "original_prediction": original_pred,
                    "modified_prediction": new_pred,
                    "modified_statement": modified,
                    "changes": removed,
                }

    else:
        # Prediction=False → add positive tokens
        added = []
        for tok, score in token_scores[:max_changes]:
            modified["statement"] += f" {tok}"
            added.append(tok)

            new_pred = bool(model.predict([make_full_text(modified)])[0])
            if new_pred != original_pred:
                return {
                    "original_prediction": original_pred,
                    "modified_prediction": new_pred,
                    "modified_statement": modified,
                    "changes": added,
                }

    return {
        "original_prediction": original_pred,
        "modified_prediction": original_pred,
        "modified_statement": modified,
        "changes": ["no flip achieved"],
    }
