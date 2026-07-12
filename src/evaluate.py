"""
evaluate.py — evaluate predictions from predict.py.

Reads outputs from predict.py and train.py:
  - predictions.csv (--predictions)
  - model.pkl       (--model)

Outputs written to --output-dir:
  - eval_report.txt       accuracy, classification report, OOV count
  - confusion_matrix.png  heatmap (requires true labels in predictions.csv)
"""

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def count_unseen_vals(data, cat_params, cat_features):
    """
    count the categorical feature values in the dataset that did not appear in training

    Parameters:
    - data: the dataset
    - cat_params: categorical parameters from the trained model
    - cat_features: list of categorical feature column names

    Returns:
    - count: the count of instances with at least one OOV value
    """
    count = 0
    classes = list(cat_params.keys())

    for _, row in data.iterrows():
        for col in cat_features:
            val = row[col]
            # check if val is unseen in any class
            if val not in cat_params[classes[0]][col]:
                # only count once per instance
                count += 1
                break
    return count


def calc_R(df, log_posterior_cols):
    """
    Calculate confidence score using posterior ratio.
    R = exp(log_post[top class] - log_post[runner-up class])

    Parameters:
    - df: predictions dataframe
    - log_posterior_cols: list of log_posterior_<class> column names

    Returns:
    - R: Series of confidence scores, NaN where overflow occurred
    """
    log_posts = df[log_posterior_cols].values
    sorted_posts = np.sort(log_posts, axis=1)
    # top minus runner-up
    diff = sorted_posts[:, -1] - sorted_posts[:, -2]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        R = np.exp(diff)

    R = pd.Series(R, index=df.index)
    R[np.isinf(R)] = np.nan
    return R


def main():
    parser = argparse.ArgumentParser(description="Evaluate a Naive Bayes classifier")
    parser.add_argument("--predictions", default="outputs/predictions.csv", help="Path to predictions.csv (from predict.py)")
    parser.add_argument("--model", default="outputs/model.pkl", help="Path to model.pkl (from train.py)")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    cat_params = model["cat_params"]
    cat_features = model["cat_features"]
    label = model["label"]
    classes = list(model["prior_prob"].keys())

    df = pd.read_csv(args.predictions)

    log_posterior_cols = [f"log_posterior_{c}" for c in classes]
    lines = []

    # classification metrics 
    has_labels = label in df.columns
    if has_labels:
        y_true = df[label]
        y_pred = df["predicted"]

        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred)
        lines.append(f"Accuracy: {acc:.4f}\n")
        lines.append("Classification Report:\n")
        lines.append(report)

        cm = confusion_matrix(y_true, y_pred, labels=classes)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        os.makedirs(args.output_dir, exist_ok=True)
        fig.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), bbox_inches="tight")
        plt.close(fig)
        lines.append(f"Confusion matrix saved to: {args.output_dir}/confusion_matrix.png\n")
    else:
        lines.append("No true labels found in predictions — skipping classification metrics.\n")

    # OOV analysis
    oov_count = count_unseen_vals(df, cat_params, cat_features)
    lines.append(f"\nInstances with OOV categorical values: {oov_count}\n")

    # confidence analysis
    R = calc_R(df, log_posterior_cols)
    df["R"] = R
    lines.append(f"\nConfidence (R) summary:\n")
    lines.append(f"  median R : {R.median():.4f}\n")
    lines.append(f"  mean R   : {R.mean():.4f}\n")
    lines.append(f"  NaN (overflow): {R.isna().sum()}\n")

    sorted_R = df["R"].dropna().sort_values()

    lines.append("\nLowest confidence predictions (R closest to 1.0):\n")
    boundary = df.loc[(df["R"] - 1).abs().nsmallest(3).index]
    for _, row in boundary.iterrows():
        lines.append(f"  R={row['R']:.4f}  predicted={row['predicted']}\n")

    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "eval_report.txt")
    with open(report_path, "w") as f:
        f.writelines(lines)


if __name__ == "__main__":
    main()