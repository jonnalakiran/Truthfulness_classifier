# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 22:27:35 2025

@author: DELL
"""

import argparse
import json
import os
import sys
import subprocess

from truth_classifier.training import train as train_model
from truth_classifier.prediction import predict as predict_one
from truth_classifier.modification import modify_statement


def cmd_train(args):
    data_path = args.data
    print(f"[TRAIN] Using dataset: {data_path}")
    results = train_model(data_path)
    print("[TRAIN] Training finished. Metrics:")
    print(results)


def cmd_predict(args):
    json_path = args.json
    if not os.path.isfile(json_path):
        print(f"[ERROR] JSON file not found: {json_path}")
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as f:
        sample = json.load(f)

    print(f"[PREDICT] Loaded JSON from: {json_path}")
    result = predict_one(sample)
    print("[PREDICT] Result:")
    print(json.dumps(result, indent=2))


def cmd_modify(args):
    json_path = args.json
    if not os.path.isfile(json_path):
        print(f"[ERROR] JSON file not found: {json_path}")
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as f:
        sample = json.load(f)

    print(f"[MODIFY] Loaded JSON from: {json_path}")
    result = modify_statement(sample)
    print("[MODIFY] Result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_demo(args):
    # Hard-coded sample statement for quick demo
    sample = {
        "statement": "The economy grew by 10% last year.",
        "subjects": "economy$finance",
        "speaker_name": "John Smith",
        "speaker_job": "Governor",
        "speaker_state": "Texas",
        "speaker_affiliation": "republican",
        "statement_context": "TV interview"
    }

    print("[DEMO] Running prediction on sample:")
    print(json.dumps(sample, indent=2))

    pred = predict_one(sample)
    print("\n[DEMO] Prediction:")
    print(json.dumps(pred, indent=2))

    print("\n[DEMO] Trying to modify statement to flip prediction...")
    mod = modify_statement(sample)
    print("\n[DEMO] Modification result:")
    print(json.dumps(mod, indent=2, ensure_ascii=False))


def cmd_eda(args):
    """
    Run the EDA script located at eda/eda.py.
    """
    eda_script = os.path.join("eda", "eda.py")
    if not os.path.isfile(eda_script):
        print(f"[ERROR] EDA script not found at {eda_script}")
        sys.exit(1)

    print(f"[EDA] Running EDA script: {eda_script}")
    # Use the current Python executable to run the script
    result = subprocess.run([sys.executable, eda_script])
    if result.returncode == 0:
        print("[EDA] Completed successfully.")
    else:
        print(f"[EDA] Script exited with code {result.returncode}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Truthfulness Classification Challenge - Runner"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = subparsers.add_parser(
        "train",
        help="Train the model on a dataset CSV"
    )
    p_train.add_argument(
        "--data",
        type=str,
        default="data/data.csv",
        help="Path to dataset CSV (default: data/data.csv)",
    )
    p_train.set_defaults(func=cmd_train)

    # predict
    p_predict = subparsers.add_parser(
        "predict",
        help="Predict truthfulness for a JSON statement"
    )
    p_predict.add_argument(
        "--json",
        type=str,
        required=True,
        help="Path to a JSON file with statement fields",
    )
    p_predict.set_defaults(func=cmd_predict)

    # modify
    p_modify = subparsers.add_parser(
        "modify",
        help="Modify a statement from JSON to flip prediction"
    )
    p_modify.add_argument(
        "--json",
        type=str,
        required=True,
        help="Path to a JSON file with statement fields",
    )
    p_modify.set_defaults(func=cmd_modify)

    # demo
    p_demo = subparsers.add_parser(
        "demo",
        help="Run a full demo (sample prediction + modification)"
    )
    p_demo.set_defaults(func=cmd_demo)

    # eda
    p_eda = subparsers.add_parser(
        "eda",
        help="Run EDA script (eda/eda.py) and generate plots"
    )
    p_eda.set_defaults(func=cmd_eda)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
