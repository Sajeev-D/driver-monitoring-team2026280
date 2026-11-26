import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.driver_monitoring_ml.models.random_forest import RandomForestClassifier
from src.driver_monitoring_ml.rf_api import run_inference, split_by_participant, train_model


def test_train_model_only_fits_provided_training_rows():
    features = np.asarray([
        [0.0, 0.0],
        [0.1, 0.0],
        [0.9, 1.0],
        [1.0, 1.0],
    ])
    labels = np.asarray([0, 0, 1, 1])

    model = train_model(features, labels, random_state=3)

    assert isinstance(model, RandomForestClassifier)
    assert run_inference(model, features).tolist() == labels.tolist()


def test_participant_split_keeps_participants_disjoint():
    data = pd.DataFrame({
        "participant_id": ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"],
        "value": range(8),
    })

    training, testing = split_by_participant(data, test_size=0.25, random_state=5)

    assert set(training["participant_id"]).isdisjoint(testing["participant_id"])
    assert len(training) + len(testing) == len(data)
