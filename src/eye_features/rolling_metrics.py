"""Adapter connecting the eye-feature time buffer to the PERCLOS engine."""

import numpy as np

from .perclos import calculate_perclos, PERCLOSConfig
from .landmarks import eye_aspect_ratio, mouth_aspect_ratio


def compute_rolling_metrics(buffer, calibration, config=None):
    """Return current window metrics or None until >=2 samples exist.

    Missing-face samples are never classified as either open or closed.
    PERCLOS is the arithmetic mean of independently calculated eye values.
    Blink and prolonged-closure events still require both eyes closed together.
    """
    if len(buffer) < 2:
        return None
    arrays = buffer.as_arrays()
    result = calculate_perclos(
        landmarks=arrays["landmarks"],
        timestamps=arrays["timestamps_ms"].astype(float) / 1000.0,
        ear_open=calibration.ear_open,
        ear_closed=calibration.ear_closed,
        face_lost=~arrays["face_found"],
        config=config or PERCLOSConfig(),
    )
    eyes = {}
    for index, name in enumerate(("right", "left")):
        eyes[name] = calculate_perclos(
            landmarks=arrays["landmarks"][:, index],
            timestamps=arrays["timestamps_ms"].astype(float) / 1000.0,
            ear_open=calibration.ear_open[index],
            ear_closed=calibration.ear_closed[index],
            face_lost=~arrays["face_found"],
            config=config or PERCLOSConfig(),
        )
    result["eyes"] = eyes
    result["perclos_raw"] = sum(eye["perclos_raw"] for eye in eyes.values()) / 2
    result["perclos_percent"] = result["perclos_raw"] * 100
    result["window_span_s"] = buffer.span_s()
    blink_durations = np.asarray([
        event["duration_s"] * 1000
        for event in result["blink_events"]
        if event["completed"]
    ], dtype=float)
    result["blink_duration_std_both_ms"] = (
        float(np.std(blink_durations, ddof=1))
        if blink_durations.size > 1 else 0.0
    )
    completed_closure_durations = np.asarray([
        event["duration_s"] * 1000
        for event in result["closure_events"]
        if event["completed"]
    ], dtype=float)
    result["longest_completed_closure_both_ms"] = (
        float(np.max(completed_closure_durations))
        if completed_closure_durations.size else 0.0
    )

    arrays = buffer.as_arrays()
    timestamps_s = arrays["timestamps_ms"].astype(float) / 1000.0
    ears = np.asarray([
        [
            eye_aspect_ratio(frame_landmarks[0]),
            eye_aspect_ratio(frame_landmarks[1]),
        ]
        for frame_landmarks in arrays["landmarks"]
    ], dtype=float)
    thresholds = calibration.p80_ear_thresholds()
    right_closed = np.isfinite(ears[:, 0]) & (ears[:, 0] <= thresholds[0])
    left_closed = np.isfinite(ears[:, 1]) & (ears[:, 1] <= thresholds[1])
    disagreement = right_closed != left_closed
    if len(timestamps_s) > 1:
        intervals = np.diff(timestamps_s)
        disagreement_s = float(sum(
            interval for interval, differs in zip(intervals, disagreement[:-1])
            if differs
        ))
    else:
        disagreement_s = 0.0
    def normalized_eye_openness(index):
        ear = ears[:, index]
        finite = np.isfinite(ear)
        if not np.any(finite):
            return float("nan")
        open_ear = calibration.ear_open[index]
        closed_ear = calibration.ear_closed[index]
        openness = (ear[finite] - closed_ear) / (open_ear - closed_ear)
        return float(np.clip(openness, 0.0, 1.0).mean())

    mouth_values = np.asarray([
        mouth_aspect_ratio(mouth) for mouth in arrays["mouth_landmarks"]
    ], dtype=float)
    mouth_finite = np.isfinite(mouth_values)
    mouth_mean = float(np.mean(mouth_values[mouth_finite])) if np.any(mouth_finite) else 0.0
    mouth_max = float(np.max(mouth_values[mouth_finite])) if np.any(mouth_finite) else 0.0
    mouth_threshold = max(mouth_mean * 1.35, 0.20)
    mouth_open_count = int(np.sum(mouth_finite & (mouth_values >= mouth_threshold)))
    mouth_open_rate = float(mouth_open_count * 60.0 / max(result["window_span_s"], 1e-6))

    pose = arrays["head_pose"]
    pose_finite = np.isfinite(pose).all(axis=1)
    pose_means = np.nanmean(pose, axis=0) if np.any(pose_finite) else np.full(3, np.nan)
    pose_std = np.nanstd(pose[pose_finite], axis=0) if np.any(pose_finite) else np.full(3, np.nan)

    gaps = np.diff(timestamps_s)
    nominal_gap = float(np.median(gaps)) if len(gaps) else 0.0
    dropped_frame_indicator = int(
        len(gaps) and nominal_gap > 0 and np.any(gaps > max(nominal_gap * 2.5, 0.20))
    )

    result["live_features"] = {
        "perclos_combined_percent": result["perclos_percent"],
        "blink_rate_both_per_min": float(result["blink_count"] * 60.0 / max(result["window_span_s"], 1e-6)),
        "mean_blink_duration_both_ms": result["average_blink_duration_ms"],
        "blink_duration_std_both_ms": result["blink_duration_std_both_ms"],
        "longest_completed_closure_both_ms": result["longest_completed_closure_both_ms"],
        "prolonged_closure_count_both": int(result["prolonged_closure_count"]),
        "eye_openness_left": normalized_eye_openness(1),
        "eye_openness_right": normalized_eye_openness(0),
        "eye_disagreement_time_s": disagreement_s,
        "mouth_aspect_ratio_mean": mouth_mean,
        "mouth_aspect_ratio_max": mouth_max,
        "mouth_open_candidate_rate_per_min": mouth_open_rate,
        "head_pitch_deg": float(pose_means[0]),
        "head_pitch_std_deg": float(pose_std[0]),
        "head_yaw_deg": float(pose_means[1]),
        "head_yaw_std_deg": float(pose_std[1]),
        "head_roll_deg": float(pose_means[2]),
        "head_roll_std_deg": float(pose_std[2]),
        "valid_data_fraction": result["valid_data_fraction"],
        "face_found_fraction_frames": 1.0 - buffer.missing_fraction(),
        "dropped_frame_indicator": dropped_frame_indicator,
    }
    result["window_span_s"] = buffer.span_s()
    # The engine's OK means data quality; a complete minute is a separate issue.
    result["window_ready"] = buffer.span_s() >= 59.5
    result["display_quality"] = (
        "WARMING_UP" if not result["window_ready"] else result["quality_flag"]
    )
    return result
