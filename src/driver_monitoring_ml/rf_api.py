from pathlib import Path
import argparse
import pandas as pd
import sys
import joblib
import json
import time
from typing import Mapping

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root)) 

from configs import config
from src.driver_monitoring_ml.models.random_forest import RandomForestClassifier
import logging

logging.basicConfig(
    filename=config.LOG_PATH,
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

MODEL_PATH = project_root / "outputs" / "models" / "drowsiness_random_forest.joblib"
METADATA_PATH = project_root / "outputs" / "models" / "drowsiness_metadata.json"

def train_model(
    training_features: pd.DataFrame | np.ndarray,
    training_labels: pd.Series | np.ndarray,
    random_state: int = 42,
):
    """Fit the custom random forest on already-prepared training rows."""
    features = np.asarray(training_features, dtype=float)
    labels = np.asarray(training_labels)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("training_features must be a non-empty 2D array")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("training_labels must have one label per feature row")
    if not np.isfinite(features).all():
        raise ValueError("training_features must be finite; impute missing values first")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("training_labels must contain only binary values 0 and 1")

    model = RandomForestClassifier(
        number_of_trees=10,
        max_tree_depth=4,
        max_features=0.7,
        random_state=random_state,
    )
    model.fit(features, labels)
    logging.info(
        "Trained custom random forest on %d rows and %d features",
        features.shape[0],
        features.shape[1],
    )
    return model


def split_by_participant(
    data: pd.DataFrame,
    participant_column: str = "participant_id",
    test_size: float = 0.20,
    random_state: int = 42,
):
    """Split rows by participant so no participant appears in both sets."""
    if participant_column not in data.columns:
        raise ValueError(f"Missing participant column: {participant_column}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    participants = np.asarray(data[participant_column].dropna().unique())
    if len(participants) < 2:
        raise ValueError("At least two participants are required for a split")
    rng = np.random.RandomState(random_state)
    rng.shuffle(participants)
    test_count = min(
        len(participants) - 1,
        max(1, int(round(len(participants) * test_size))),
    )
    test_participants = participants[:test_count]
    train_participants = participants[test_count:]
    train_data = data[data[participant_column].isin(train_participants)]
    test_data = data[data[participant_column].isin(test_participants)]
    if train_data.empty or test_data.empty:
        raise ValueError("Participant split produced an empty train or test set")
    return train_data, test_data

def save_model(model, model_path: Path | str | None = None):
    """@brief Serialize a trained random forest classifier to MODEL_PATH.

    @param model The classifier to save.
    @return The path to the saved model file.
    """
    destination = Path(model_path) if model_path is not None else MODEL_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)

    # serializes (saves) your trained Python model object from RAM onto your hard drive
    joblib.dump(model, destination)
    logging.info("Saved model to %s", destination)
    return destination

def run_inference(model, input_data: pd.DataFrame):
    """@brief Predict labels for the supplied feature rows.

    @param model The fitted random forest classifier.
    @param input_data DataFrame containing model features in training column order.
    @return A NumPy array containing one prediction per input row.
    """
    if isinstance(input_data, pd.DataFrame):
        predictions = model.predict(input_data)
    else:
        predictions = model.predict(np.asarray(input_data, dtype=float))

    # returns a numpy array of predictions (0 or 1) for each row in the input data
    return predictions 

def load_model(model_path: Path | str | None = None):
    """@brief Load the classifier saved at MODEL_PATH.

    @return The deserialized random forest classifier.
    @throws FileNotFoundError If no saved model exists at MODEL_PATH.
    """
    source = Path(model_path) if model_path is not None else MODEL_PATH
    if not source.is_file():
        logging.error("No trained model found at %s. Call train_model first.", source)
        raise FileNotFoundError(f"No trained model found at {source}. Call train_model first.")

    # deserializes (loads) your trained Python model object from your hard drive into RAM
    return joblib.load(source)


def load_inference_metadata(metadata_path: Path | str):
    """Load and validate a serialized model metadata JSON file."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"No model metadata found at {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    feature_columns = list(metadata["feature_columns"])
    if not feature_columns:
        raise ValueError("Model metadata contains no feature_columns")
    return metadata


def run_live_inference(
    model,
    features: Mapping[str, float],
    feature_columns: list[str] | None = None,
    impute_values: Mapping[str, float] | None = None,
):
    """Validate live features and return a label/probability prediction."""
    if feature_columns is None:
        feature_columns = list(config.FEATURE_COLUMNS)

    missing = [name for name in feature_columns if name not in features]
    if missing:
        raise ValueError(f"Missing live feature columns: {missing}")

    values = np.asarray([
        np.nan if features[name] is None else float(features[name])
        for name in feature_columns
    ], dtype=float)
    if np.isinf(values).any():
        raise ValueError("Live inference features cannot contain infinity")

    missing_mask = np.isnan(values)
    if np.any(missing_mask):
        if impute_values is None:
            raise ValueError("Missing live features require training medians")
        for index in np.flatnonzero(missing_mask):
            name = feature_columns[index]
            if name not in impute_values:
                raise ValueError(f"No training median available for feature '{name}'")
            values[index] = float(impute_values[name])
    if not np.isfinite(values).all():
        raise ValueError("Live inference features must be finite after imputation")

    label = int(run_inference(model, values.reshape(1, -1))[0])

    return {
        "label": label,
        "status": "OK",
        "probability": None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train the project random forest from a labeled CSV dataset"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=project_root / "data" / "raw" / "combined.csv",
    )
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    args = parser.parse_args()

    feature_columns = list(config.FEATURE_COLUMNS)
    label_column = config.LABEL_COLUMN
    participant_column = "participant_id"
    data = pd.read_csv(args.csv, low_memory=False)
    required_columns = feature_columns + [label_column, participant_column]
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Training CSV is missing required columns: {missing_columns}")

    data = data.dropna(subset=[label_column, participant_column]).copy()
    data[label_column] = pd.to_numeric(data[label_column], errors="raise").astype(int)
    labels = set(data[label_column].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected binary labels 0/1, found: {sorted(labels)}")

    train_data, test_data = split_by_participant(data, participant_column)
    train_features = train_data[feature_columns].apply(pd.to_numeric, errors="raise")
    test_features = test_data[feature_columns].apply(pd.to_numeric, errors="raise")
    feature_medians = train_features.median()
    unusable_columns = feature_medians[feature_medians.isna()].index.tolist()
    if unusable_columns:
        raise ValueError(
            f"Training partition has no values for feature columns: {unusable_columns}"
        )
    train_features = train_features.fillna(feature_medians)
    test_features = test_features.fillna(feature_medians)

    logging.info("Training dataset: %s", args.csv)
    logging.info(
        "Participant split: %d train participants, %d test participants; "
        "%d train rows, %d test rows",
        train_data[participant_column].nunique(),
        test_data[participant_column].nunique(),
        len(train_data),
        len(test_data),
    )
    start_time = time.perf_counter()
    model = train_model(
        train_features,
        train_data[label_column].to_numpy(),
    )
    training_seconds = time.perf_counter() - start_time

    predictions = run_inference(model, test_features)
    actual = test_data[label_column].to_numpy()
    true_positive = int(np.sum((actual == 1) & (predictions == 1)))
    true_negative = int(np.sum((actual == 0) & (predictions == 0)))
    false_positive = int(np.sum((actual == 0) & (predictions == 1)))
    false_negative = int(np.sum((actual == 1) & (predictions == 0)))
    accuracy = float(np.mean(actual == predictions))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    confusion = np.asarray([
        [true_negative, false_positive],
        [false_negative, true_positive],
    ])
    report = (
        f"accuracy: {accuracy:.4f}\n"
        f"precision (drowsy): {precision:.4f}\n"
        f"recall (drowsy): {recall:.4f}\n"
        f"f1 (drowsy): {f1:.4f}"
    )
    logging.info("Evaluation:\n%s", report)
    logging.info("Confusion matrix:\n%s", confusion)
    logging.info("Training time: %.3f seconds", training_seconds)
    print(report)
    print("Confusion matrix:")
    print(confusion)

    save_model(model, args.model)
    metadata = {
        "feature_columns": feature_columns,
        "label_column": label_column,
        "positive_label": 1,
        "participant_split_seed": 42,
        "train_participants": int(train_data[participant_column].nunique()),
        "test_participants": int(test_data[participant_column].nunique()),
        "participant_drowsiness_rates": {
            str(participant): float(rate)
            for participant, rate in data.groupby(participant_column)[
                label_column
            ].mean().items()
        },
        "feature_medians": {
            column: float(value) for column, value in feature_medians.items()
        },
        "dataset": str(args.csv),
    }
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logging.info("Saved model metadata to %s", args.metadata)


if __name__ == "__main__":
    main()
