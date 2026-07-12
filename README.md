# Naive Bayes Classifier

A machine learning pipeline for multi-class classification, built from scratch using a Naive Bayes algorithm. 

## Pipeline Overview

The pipeline is split into four steps, each a standalone script. Run them in order:

```
preprocess → train → predict → evaluate
```

---

## Scripts

### `src/preprocess.py` - Clean the data
Loads a raw CSV dataset, figures out which columns are numerical and which are categorical, and removes any rows with missing values. Saves a cleaned version of the data and a record of the feature names for the next steps.

```bash
python3 src/preprocess.py --data data/train.csv --label income
```

**Options:**
- `--data` - path to your input CSV file
- `--label` - the column name you want to predict
- `--skip-cols` - any columns to ignore (e.g. ID columns)
- `--output-dir` - where to save outputs (default: `outputs/`)

---

### `src/train.py` - Train the model
Reads the cleaned training data and learns the patterns in it. Uses Gaussian Naive Bayes for numerical features and Laplace-smoothed Naive Bayes for categorical features. Saves the trained model to disk.

```bash
python3 src/train.py --data outputs/train_clean.csv
```

**Options:**
- `--data` - path to the cleaned training CSV (from preprocess)
- `--features` - path to the features config (default: `outputs/features.json`)
- `--output-dir` - where to save the model (default: `outputs/`)

---

### `src/predict.py` - Make predictions
Loads the trained model and runs it on a dataset. Saves a CSV with the original data plus a `predicted` column and the model's confidence scores for each class.

```bash
python3 src/predict.py --data outputs/test_clean.csv
```

**Options:**
- `--data` - path to the cleaned CSV to predict on (from preprocess)
- `--model` - path to the trained model (default: `outputs/model.pkl`)
- `--output-dir` - where to save predictions (default: `outputs/`)

---

### `src/evaluate.py` - Measure performance
Reads the predictions and reports how well the model did. If the dataset has true labels it computes accuracy, precision, recall, and F1 score, and saves a confusion matrix image. Also reports how many instances had unseen values and which predictions the model was least confident about.

```bash
python3 src/evaluate.py
```

**Options:**
- `--predictions` - path to predictions CSV (default: `outputs/predictions.csv`)
- `--model` - path to the trained model (default: `outputs/model.pkl`)
- `--output-dir` - where to save the report and confusion matrix (default: `outputs/`)

---

## Full Example

```bash
python3 src/preprocess.py --data data/train.csv --label income --skip-cols fnlwgt
python3 src/train.py      --data outputs/train_clean.csv
python3 src/predict.py    --data outputs/test_clean.csv
python3 src/evaluate.py
```

## Dependencies

- `pandas`
- `numpy`
- `scikit-learn`
- `seaborn`
- `matplotlib`