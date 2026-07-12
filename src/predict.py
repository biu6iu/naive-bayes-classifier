"""
predict.py — run a trained Naive Bayes classifier on new data.

Reads outputs from train.py:
  - model.pkl (--model)

Outputs written to --output-dir:
  - predictions.csv    original data + predicted label + log posterior per class
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd


def gaussian_log_prob(x, mean, var):
    """
    calculate the log probability of x

    Parameters:
    - x: observed feature value
    - mean: mean of the Gaussian distribution
    - var: variance of the Gaussian distribution

    Returns:
    - log P(x | mean, var)
    """
    return -0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var)


def predict(instance, priors, gaussian_params, cat_params, class_counts, k_values, cat_features, cont_features, alpha=1):
    """
    Predict using the trained NB classifier

    Parameters:
    - instance: a row of the test set
    - priors: prior probabilities of observing each label class
    - gaussian_params: mean and var of each continuous feature class
    - cat_params: likelihood of observing each categorical feature class given a label class
    - class_counts: count of training instances per class
    - k_values: number of unique values per categorical feature
    - cat_features: list of categorical feature column names
    - cont_features: list of continuous feature column names
    - alpha: Laplace smoothing parameter

    Returns:
    - predicted_class: the class that is predicted by the classifier
    - posterior_prob: dictionary of the posterior prob for each class
    """
    posterior_prob = {}

    for c in priors:
        # start with log prior
        posterior = np.log(priors[c])

        # add likelihood for continuous features
        for col in cont_features:
            mean = gaussian_params[c][col]['mean']
            var = gaussian_params[c][col]['var']
            posterior += gaussian_log_prob(instance[col], mean, var)

        # add likelihood for categorical features
        for col in cat_features:
            val = instance[col]
            # make sure val is seen in training
            if val in cat_params[c][col]:
                prob = cat_params[c][col][val]
            # if it is oov, use laplace smoothed prob
            else:
                prob = alpha / (class_counts[c] + alpha * k_values[col])
            posterior += np.log(prob)

        posterior_prob[c] = posterior

    predicted_class = max(posterior_prob, key=lambda c: posterior_prob[c])
    return predicted_class, posterior_prob


def main():
    parser = argparse.ArgumentParser(description="Run inference with a trained Naive Bayes classifier")
    parser.add_argument("--data", required=True, help="Path to cleaned CSV to predict on")
    parser.add_argument("--model", default="outputs/model.pkl", help="Path to model.pkl")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    prior_prob = model["prior_prob"]
    gaussian_params = model["gaussian_params"]
    cat_params = model["cat_params"]
    class_counts = model["class_counts"]
    k_values = model["k_values"]
    cat_features = model["cat_features"]
    cont_features = model["cont_features"]

    data = pd.read_csv(args.data)

    results = data.apply(
        lambda row: predict(row, prior_prob, gaussian_params, cat_params, class_counts, k_values, cat_features, cont_features),
        axis=1
    )

    data["predicted"] = results.apply(lambda x: x[0])
    for c in prior_prob:
        data[f"log_posterior_{c}"] = results.apply(lambda x: x[1][c])

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "predictions.csv")
    data.to_csv(out_path, index=False)

if __name__ == "__main__":
    main()
