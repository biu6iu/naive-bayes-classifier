"""
preprocess.py — load raw CSV data, identify feature types, and drop missing values.

Outputs written to outputs/:
  - {split}_clean.csv     cleaned data
  - features.json         cat_features and cont_features lists
"""

import argparse
import json
import os
from pathlib import Path
import pandas as pd


def split_cat_cont_features(data, label, skip_cols=None):
    """
    splits the features into continuous and categorical

    Parameters:
    - data: the data set
    - label: the target label column name
    - skip_cols: list of columns to exclude 

    Returns:
    - cat_features: list of the categorical features
    - cont_features: list of the continuous features
    """

    skip = set([label] + (skip_cols or []))
    cat_features = []
    cont_features = []

    for col in data.columns:
        if col in skip:
            continue
        if data[col].dtype in ['int64', 'float64']:
            cont_features.append(col)
        else:
            cat_features.append(col)
    return cat_features, cont_features


def preprocess(input_path: str, output_dir: str, label: str, skip_cols: list = None):
    data = pd.read_csv(input_path)
    cat_features, cont_features = split_cat_cont_features(data, label, skip_cols)

    data = data.dropna(subset=(cat_features + cont_features))

    os.makedirs(output_dir, exist_ok=True)
    stem = Path(input_path).stem
    out_path = os.path.join(output_dir, f"{stem}_clean.csv")
    data.to_csv(out_path, index=False)

    return cat_features, cont_features, out_path
    

def main():
    parser = argparse.ArgumentParser(description="Preprocess a CSV dataset for Naive Bayes classification")
    parser.add_argument("--data", required=True, help="Path to the input CSV file")
    parser.add_argument("--label", required=True, help="Name of the target label column")
    parser.add_argument("--skip-cols", nargs="*", default=[], help="Column names to exclude from features")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    cat_features, cont_features, out_path = preprocess(args.data, args.output_dir, args.label, args.skip_cols)

    features = {"cat_features": cat_features, "cont_features": cont_features, "label": args.label}
    with open(os.path.join(args.output_dir, "features.json"), "w") as f:
        json.dump(features, f, indent=2)

if __name__ == "__main__":
    main()