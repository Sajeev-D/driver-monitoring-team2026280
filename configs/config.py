from pathlib import Path

FEATURE_COLUMNS: list[str] = [
    "perclos_combined_percent",
    "blink_rate_both_per_min",
    "mean_blink_duration_both_ms",
    "blink_duration_std_both_ms",
    "longest_completed_closure_both_ms",
    "prolonged_closure_count_both",
    "eye_openness_left",
    "eye_openness_right",
    "eye_disagreement_time_s",
    "mouth_aspect_ratio_mean",
    "mouth_aspect_ratio_max",
    "mouth_open_candidate_rate_per_min",
    "head_pitch_deg",
    "head_pitch_std_deg",
    "head_yaw_deg",
    "head_yaw_std_deg",
    "head_roll_deg",
    "head_roll_std_deg",
    "valid_data_fraction",
    "face_found_fraction_frames",
    "dropped_frame_indicator",
]

LABEL_COLUMN: str = "drowsiness_label"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "model.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)