from types import SimpleNamespace

import numpy as np

from scripts.demo_webcam_perclos import (
    DARK_THEME,
    LANDMARK_GREEN,
    LIGHT_THEME,
    draw_landmarks,
    draw_graph,
    draw_panel,
    model_display_state,
)


def test_model_display_shows_na_during_initial_window():
    metrics = {"window_ready": False}
    prediction = {"label": 0, "status": "WARMING_UP", "probability": None}

    assert model_display_state(metrics, prediction) == (
        "N/A",
        "Collecting first minute",
        LIGHT_THEME["muted"],
    )


def test_model_display_shows_classification_after_window_is_ready():
    metrics = {"window_ready": True}
    prediction = {"label": 1, "status": "OK", "probability": 0.87}

    assert model_display_state(metrics, prediction) == (
        "Drowsy",
        "Drowsy probability: 0.87",
        LIGHT_THEME["red"],
    )


def test_model_display_does_not_show_a_class_for_invalid_prediction():
    metrics = {"window_ready": True}
    prediction = {"label": 0, "status": "INVALID_FEATURES", "probability": None}

    label, detail, color = model_display_state(metrics, prediction)

    assert label == "N/A"
    assert detail == "Invalid Features"
    assert color == LIGHT_THEME["muted"]


def test_model_display_shows_alert_when_valid_prediction_has_no_probability():
    metrics = {"window_ready": True}
    prediction = {"label": 0, "status": "OK", "probability": None}

    assert model_display_state(metrics, prediction) == (
        "Alert",
        "Live model classification",
        LIGHT_THEME["green"],
    )


class EmptyBuffer:
    def as_arrays(self):
        return {"timestamps_ms": np.array([], dtype=np.int64)}

    def missing_fraction(self):
        return 0.0


class FakeCalibration:
    def p80_ear_thresholds(self):
        return (0.2, 0.2)


def test_dark_theme_changes_dashboard_and_graph_backgrounds():
    buffer = EmptyBuffer()
    calibration = FakeCalibration()
    panels = {}
    graphs = {}

    for name, theme in (("light", LIGHT_THEME), ("dark", DARK_THEME)):
        panels[name] = draw_panel(
            660, None, calibration, buffer, True, 0.2, 0.2, 30, (0, 0, 0),
            theme=theme,
        )
        graphs[name] = np.zeros((135, 360, 3), dtype=np.uint8)
        draw_graph(
            graphs[name], buffer, calibration, graph_top=0, theme=theme
        )

        assert tuple(panels[name][10, 10]) == theme["background"]
        assert tuple(panels[name][550, 20]) == theme["card"]
        assert tuple(graphs[name][100, 100]) == theme["background"]

    assert not np.array_equal(panels["light"], panels["dark"])


def test_draw_landmarks_includes_mouth_points_and_skips_nonfinite_points():
    result = SimpleNamespace(
        face_found=True,
        landmarks=np.array([[[10, 10]], [[15, 10]]], dtype=np.float32),
        mouth_landmarks=np.array([[20, 20], [25, 20], [np.nan, 24]], dtype=np.float32),
    )
    frame = np.zeros((40, 40, 3), dtype=np.uint8)

    draw_landmarks(frame, result)

    assert tuple(frame[10, 10]) == LANDMARK_GREEN
    assert tuple(frame[20, 20]) == LANDMARK_GREEN
