"""
train.py — fit a Naive Bayes classifier on preprocessed data.

Reads outputs from preprocess.py:
  - cleaned CSV (--data)
  - features.json (--features)

Outputs written to --output-dir:
  - model.pkl    trained model parameters (prior_prob, gaussian_params,
                 cat_params, class_counts, k_values)
"""

import argparse
import json
import os
import pickle

import pandas as pd


def gaussian_NB(data, label_classes, cont_features, label):
    """
    get the mean and variance of each continuous feature class.

    Parameters:
    - data: the data set
    - label_classes: the label classes
    - cont_features: list of continuous feature column names
    - label: target label column name

    Returns:
    - gaussian_params: dictionary that stores the mean and variance. gaussian_params[class][feature] = {'mean': ..., 'var': ...}
    """
    gaussian_params = {}

    for c in label_classes:
        gaussian_params[c] = {}
        class_data = data[data[label] == c]
        for col in cont_features:
            gaussian_params[c][col] = {
                'mean': class_data[col].mean(),
                'var': class_data[col].var(ddof=0)
            }
    return gaussian_params


def cat_NB(data, label_classes, cat_features, label, alpha):
    """
    gets the Laplace-smoothed likelihood probabilities of the categorical features

    Parameters:
    - data: the data set
    - label_classes: the label classes
    - cat_features: list of categorical feature column names
    - label: target label column name
    - alpha: pseudocount for Laplace smoothing

    Returns:
    - cat_params: dictionary that stores the likelihood. cat_params[class][feature][value] = likelihood probability
    """
    counts = {}
    cat_params = {}

    k_values = {col: data[col].nunique() for col in cat_features}

    for col in cat_features:
        counts[col] = data.groupby(label)[col].value_counts()

    class_counts = data.groupby(label).size()

    for c in label_classes:
        cat_params[c] = {}
        for col in cat_features:
            cat_params[c][col] = {}
            for val in data[col].unique():
                # handle missing values with Laplace smoothing
                count = counts[col][c].get(val, 0)
                cat_params[c][col][val] = (count + alpha) / (class_counts[c] + alpha * k_values[col])

    return cat_params


def train(data, cat_features, cont_features, label):
    """
    train the NB classifier on the dataset

    Parameters:
    - data: the data set
    - cat_features: list of categorical feature column names
    - cont_features: list of continuous feature column names
    - label: target label column name

    Returns:
    - prior_prob: the prior_prob of observing a label class
    - gaussian_params: the mean and variance of each continuous feature class
    - cat_params: the likelihood of observing each categorical feature for each label class
    - class_counts: count of training instances per class
    - k_values: number of unique values per categorical feature
    """
    label_classes = data[label].unique()
    # prior probabilities
    prior_prob = (data[label].value_counts() / len(data)).to_dict()

    # gaussian params
    gaussian_params = gaussian_NB(data, label_classes, cont_features, label)

    # cat params
    cat_params = cat_NB(data, label_classes, cat_features, label, alpha=1)

    # store class counts and k values for oov handling in predict
    class_counts = {}
    for c in label_classes:
        class_counts[c] = (data[label] == c).sum()

    k_values = {}
    for col in cat_features:
        k_values[col] = data[col].nunique()

    return prior_prob, gaussian_params, cat_params, class_counts, k_values


def main():
    parser = argparse.ArgumentParser(description="Train a Naive Bayes classifier")
    parser.add_argument("--data", required=True, help="Path to cleaned training CSV")
    parser.add_argument("--features", default="outputs/features.json", help="Path to features.json")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    with open(args.features) as f:
        features = json.load(f)

    cat_features = features["cat_features"]
    cont_features = features["cont_features"]
    label = features["label"]

    data = pd.read_csv(args.data)

    prior_prob, gaussian_params, cat_params, class_counts, k_values = train(data, cat_features, cont_features, label)

    model = {
        "prior_prob": prior_prob,
        "gaussian_params": gaussian_params,
        "cat_params": cat_params,
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "k_values": k_values,
        "cat_features": cat_features,
        "cont_features": cont_features,
        "label": label,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

if __name__ == "__main__":
    main()
