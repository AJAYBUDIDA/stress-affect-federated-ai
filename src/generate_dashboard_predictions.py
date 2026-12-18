"""
AI-Based Real-Time Stress and Affect Detection Using Federated Learning and Explainable AI
Precomputed Dashboard Predictions Generation Module
Generates results/dashboard_predictions.json using actual PyTorch FedAvg & Centralized model
inferences alongside per-window SHAP local explanations.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap

# Add root directory to module search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import StressClassifier

CLASS_MAP_REV = {0: 'Neutral', 1: 'Stress', 2: 'Amusement'}

SIGNAL_LABELS = {
    "ecg": "ECG",
    "eda": "Electrodermal Activity (EDA)",
    "temp": "Skin Temperature",
    "resp": "Respiration",
    "emg": "Muscle EMG",
    "acc_x": "Accel X-Axis",
    "acc_y": "Accel Y-Axis",
    "acc_z": "Accel Z-Axis",
    "acc_mag": "Motion Magnitude",
    "bvp": "Blood Volume Pulse (BVP)",
    "hr": "Heart Rate"
}

STAT_LABELS = {
    "mean": "Mean",
    "std": "Variability",
    "min": "Min",
    "max": "Max"
}

SIGNAL_THEORY = {
    "eda": "Electrodermal activity (skin conductance) directly reflects sweat-gland activation controlled by the sympathetic nervous system ('fight-or-flight' arousal).",
    "hr": "Heart rate captures autonomic cardiovascular arousal—stress typically elevates or destabilizes heart rate, while calm states stay steady.",
    "bvp": "Blood Volume Pulse reflects peripheral blood-flow pulse amplitude tied to sympathetic/parasympathetic balance.",
    "ecg": "Chest ECG waveform variability captures beat-to-beat cardiac rhythm and autonomic nervous system load.",
    "temp": "Peripheral skin temperature shifts with blood-vessel constriction (stress) or relaxation/vasodilation (calm or amusement).",
    "resp": "Respiration depth and rhythm shift noticeably during acute stress, deep breathing, or laughter.",
    "emg": "Skeletal muscle electrical activity (EMG) reflects physical tension or expressive facial/upper-body muscle engagement.",
    "acc_x": "Body posture and directional movement along the X-axis help separate restless/expressive states from still resting baselines.",
    "acc_y": "Directional movement along the Y-axis captures upper-body or wrist posture shifts.",
    "acc_z": "Z-axis acceleration reflects torso/wrist orientation and physical motion intensity.",
    "acc_mag": "Overall motion magnitude measures total physical restlessness or expressive movement during the 5-second window."
}

STATE_THEORY = {
    "Stress": "Physiological Stress State: Driven by sympathetic nervous system activation (heightened arousal, altered sweat/EDA, cardiac rhythm, thermal shift, or tense posture).",
    "Amusement": "Positive Affect (Amusement): Reflects relaxed/engaged parasympathetic & expressive patterns (warmer skin temperature, expressive motion/breathing, lower tension).",
    "Neutral": "Baseline Neutral State: Reflects calm homeostasis with steady resting cardiac, electrodermal, thermal, and posture measurements."
}


def describe_feature(feature_name):
    """Converts a raw WESAD feature identifier into a readable physiological label."""
    parts = feature_name.split("_")
    location = "Chest" if parts[0] == "c" else "Wrist" if parts[0] == "w" else ""
    stat = STAT_LABELS.get(parts[-1], parts[-1])
    signal_key = "_".join(parts[1:-1])
    signal = SIGNAL_LABELS.get(signal_key, signal_key.upper())
    return f"{location} {signal} ({stat})".strip()


def get_signal_key(feature_name):
    parts = feature_name.split("_")
    return "_".join(parts[1:-1])


def build_human_theory(pred_label, true_label, subject_id, confidence_pct, pos_contribs, neg_contribs):
    """Creates a plain-English physiological & AI theory explanation for human readers."""
    state_desc = STATE_THEORY.get(pred_label, "")
    seen_signals = set()
    sensor_reasons = []
    for item in pos_contribs:
        sig_key = get_signal_key(item["feature"])
        if sig_key in seen_signals:
            continue
        seen_signals.add(sig_key)
        theory = SIGNAL_THEORY.get(sig_key)
        if theory:
            sensor_reasons.append(f"{describe_feature(item['feature'])}: {theory}")
        if len(sensor_reasons) >= 2:
            break

    reasons_text = " ".join(sensor_reasons) if sensor_reasons else (
        "Combined multi-sensor patterns pushed the model toward this affect state."
    )

    mismatch_note = ""
    if pred_label != true_label:
        mismatch_note = (
            f"Why True={true_label} vs Predicted={pred_label}? Subject {subject_id} was completely held out "
            f"during training (unseen person). Because baseline skin temperature, heart rate, and posture differ "
            f"from person to person, {subject_id}'s {true_label} baseline features in this window overlapped with "
            f"the {pred_label} profile learned from training subjects S2–S15."
        )

    return {
        "state_overview": state_desc,
        "physiological_reasoning": f"At {confidence_pct:.1f}% confidence, the top sensor signals influencing this {pred_label} decision are: {reasons_text}",
        "mismatch_note": mismatch_note
    }


def build_explanation_summary(pred_label, confidence_pct, pos_contribs, neg_contribs):
    """Builds a concise plain-English explanation from a window's top SHAP attributions."""
    if pos_contribs:
        top_pos = ", ".join(
            f"{describe_feature(item['feature'])} = {item['feature_value']:.2f} (+{item['shap_value']:.3f})"
            for item in pos_contribs[:3]
        )
        pos_clause = f"driven upward by {top_pos}"
    else:
        pos_clause = "with no strong positive feature push"

    if neg_contribs:
        top_neg = neg_contribs[0]
        neg_clause = (
            f"; offset slightly by {describe_feature(top_neg['feature'])} "
            f"= {top_neg['feature_value']:.2f} ({top_neg['shap_value']:.3f})"
        )
    else:
        neg_clause = ""

    return f"Predicted {pred_label} ({confidence_pct:.1f}% confidence), {pos_clause}{neg_clause}."


def generate_dashboard_predictions():
    """
    Loads WESAD dataset, filters for unseen test subjects S16 and S17,
    runs inferences via both PyTorch FedAvg global model and Centralized baseline,
    computes per-window SHAP attributions using training subjects S2-S15 as background,
    and exports formatted JSON structure to results/dashboard_predictions.json.
    """
    csv_path = os.path.join("data", "processed", "wesad_features.csv")
    fl_scaler_path = os.path.join("models", "federated_scaler.pkl")
    fl_model_path = os.path.join("models", "federated_global_model.pth")
    cent_scaler_path = os.path.join("models", "scaler.pkl")
    cent_model_path = os.path.join("models", "centralized_model.pth")
    output_json_path = os.path.join("results", "dashboard_predictions.json")

    for req_path in [csv_path, fl_scaler_path, fl_model_path, cent_scaler_path, cent_model_path]:
        if not os.path.exists(req_path):
            raise FileNotFoundError(f"Required file not found at {req_path}")

    # Load dataset & separate training background (S2-S15) from unseen test subjects (S16, S17)
    df = pd.read_csv(csv_path)
    metadata_cols = ['subject_id', 'label', 'label_name', 'window_id']
    feature_cols = [c for c in df.columns if c not in metadata_cols]

    train_subjects = ['S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'S13', 'S14', 'S15']
    test_subjects = ['S16', 'S17']

    train_df = df[df['subject_id'].isin(train_subjects)].copy().reset_index(drop=True)
    test_df = df[df['subject_id'].isin(test_subjects)].copy().reset_index(drop=True)

    # Load scalers and models
    fl_scaler = joblib.load(fl_scaler_path)
    cent_scaler = joblib.load(cent_scaler_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    fl_model = StressClassifier(input_dim=len(feature_cols), num_classes=3).to(device)
    fl_model.load_state_dict(torch.load(fl_model_path, map_location=device))
    fl_model.eval()

    cent_model = StressClassifier(input_dim=len(feature_cols), num_classes=3).to(device)
    cent_model.load_state_dict(torch.load(cent_model_path, map_location=device))
    cent_model.eval()

    # Batch inference on all unseen test windows
    X_test_raw = test_df[feature_cols].values
    X_test_fl = fl_scaler.transform(X_test_raw)
    X_test_cent = cent_scaler.transform(X_test_raw)

    with torch.no_grad():
        fl_probs_all = torch.softmax(
            fl_model(torch.tensor(X_test_fl, dtype=torch.float32).to(device)), dim=1
        ).cpu().numpy()
        cent_probs_all = torch.softmax(
            cent_model(torch.tensor(X_test_cent, dtype=torch.float32).to(device)), dim=1
        ).cpu().numpy()

    # Compute per-window SHAP attributions using training subjects S2-S15 as background
    np.random.seed(42)
    bg_raw = train_df[feature_cols].values
    bg_indices = np.random.choice(len(bg_raw), size=min(100, len(bg_raw)), replace=False)
    bg_scaled = fl_scaler.transform(bg_raw[bg_indices])

    prob_model = nn.Sequential(fl_model, nn.Softmax(dim=1)).to(device)
    prob_model.eval()

    print(f"Computing per-window SHAP explanations for {len(test_df)} test windows...")
    explainer = shap.GradientExplainer(
        prob_model,
        torch.tensor(bg_scaled, dtype=torch.float32).to(device)
    )
    shap_vals = explainer.shap_values(
        torch.tensor(X_test_fl, dtype=torch.float32).to(device),
        nsamples=100
    )

    if isinstance(shap_vals, list):
        shap_vals_3d = np.stack(shap_vals, axis=-1)
    else:
        shap_vals_3d = np.array(shap_vals)

    predictions_list = []
    print(f"Packaging predictions & XAI for {len(test_df)} test windows across subjects {test_subjects}...")

    for idx, row in test_df.iterrows():
        probs = fl_probs_all[idx]
        pred_class_idx = int(np.argmax(probs))
        pred_label_name = CLASS_MAP_REV[pred_class_idx]
        pred_confidence_pct = round(float(probs[pred_class_idx]) * 100, 2)

        cent_probs = cent_probs_all[idx]
        cent_pred_idx = int(np.argmax(cent_probs))
        cent_pred_label = CLASS_MAP_REV[cent_pred_idx]
        cent_conf_pct = round(float(cent_probs[cent_pred_idx]) * 100, 2)

        # Per-window SHAP attributions for the predicted class
        window_shap = shap_vals_3d[idx, :, pred_class_idx]
        feature_contribs = [
            {
                "feature": f_name,
                "label": describe_feature(f_name),
                "feature_value": round(float(f_val), 4),
                "shap_value": round(float(s_val), 5)
            }
            for f_name, f_val, s_val in zip(feature_cols, X_test_raw[idx], window_shap)
        ]

        pos_contribs = sorted(
            [fc for fc in feature_contribs if fc["shap_value"] > 0],
            key=lambda x: x["shap_value"],
            reverse=True
        )[:5]
        neg_contribs = sorted(
            [fc for fc in feature_contribs if fc["shap_value"] < 0],
            key=lambda x: x["shap_value"]
        )[:5]

        explanation_summary = build_explanation_summary(
            pred_label_name, pred_confidence_pct, pos_contribs, neg_contribs
        )
        human_theory = build_human_theory(
            pred_label_name, str(row['label_name']), str(row['subject_id']),
            pred_confidence_pct, pos_contribs, neg_contribs
        )

        # Extract actual sensor metrics from dataset row
        sensor_display = {
            "wrist_temp_mean": round(float(row.get('w_temp_mean', 0.0)), 2),
            "wrist_temp_min": round(float(row.get('w_temp_min', 0.0)), 2),
            "wrist_temp_max": round(float(row.get('w_temp_max', 0.0)), 2),
            "wrist_hr_mean": round(float(row.get('w_hr_mean', 0.0)), 1),
            "wrist_hr_min": round(float(row.get('w_hr_min', 0.0)), 1),
            "wrist_hr_max": round(float(row.get('w_hr_max', 0.0)), 1),
            "wrist_eda_mean": round(float(row.get('w_eda_mean', 0.0)), 4),
            "chest_ecg_mean": round(float(row.get('c_ecg_mean', 0.0)), 4),
            "chest_ecg_std": round(float(row.get('c_ecg_std', 0.0)), 4),
            "chest_eda_mean": round(float(row.get('c_eda_mean', 0.0)), 4),
            "chest_resp_mean": round(float(row.get('c_resp_mean', 0.0)), 3),
            "chest_acc_mag_mean": round(float(row.get('c_acc_mag_mean', 0.0)), 3),
            "wrist_acc_mag_mean": round(float(row.get('w_acc_mag_mean', 0.0)), 3)
        }

        entry = {
            "window_index": idx,
            "window_id": str(row['window_id']),
            "subject_id": str(row['subject_id']),
            "true_label": str(row['label_name']),
            "predicted_label": pred_label_name,
            "prediction_confidence": pred_confidence_pct,
            "class_probabilities": {
                "Neutral": round(float(probs[0]) * 100, 2),
                "Stress": round(float(probs[1]) * 100, 2),
                "Amusement": round(float(probs[2]) * 100, 2)
            },
            "centralized_predicted_label": cent_pred_label,
            "centralized_confidence": cent_conf_pct,
            "sensor_values": sensor_display,
            "xai": {
                "explainer": "SHAP GradientExplainer",
                "explained_class": pred_label_name,
                "top_positive_features": pos_contribs,
                "top_negative_features": neg_contribs,
                "summary": explanation_summary,
                "human_theory": human_theory
            }
        }
        predictions_list.append(entry)

    out_data = {
        "model": "federated_global_model",
        "test_subjects": test_subjects,
        "total_test_windows": len(predictions_list),
        "predictions": predictions_list
    }

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)

    print(f"Successfully saved {len(predictions_list)} predictions + SHAP explanations to {output_json_path}")
    return out_data


if __name__ == "__main__":
    generate_dashboard_predictions()
