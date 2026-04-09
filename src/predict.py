import json
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd


ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


def _load_metadata() -> Dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model metadata not found. Train the pipeline first with: python src/hd_pipeline.py"
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Train the pipeline first with: python src/hd_pipeline.py"
        )
    return joblib.load(MODEL_PATH)


def _label_name(label: int, label_map: Dict) -> str:
    if str(label) in label_map:
        return label_map[str(label)]
    if label in label_map:
        return label_map[label]
    return str(label)


def explain_prediction(input_row: pd.Series, predicted_label: int) -> str:
    cag = float(input_row["cag_repeat_count"])
    symptom_burden = (
        float(input_row["movement_symptoms"])
        + float(input_row["cognitive_decline"])
        + float(input_row["behavioral_changes"])
    )
    mutation = int(input_row["htt_gene_mutation"])

    reasons: List[str] = []

    if cag >= 36:
        reasons.append("CAG count is in disease-associated range (>=36)")
    elif cag >= 27:
        reasons.append("CAG count is in at-risk range (27-35)")
    else:
        reasons.append("CAG count is in healthy range (<27)")

    if symptom_burden >= 4:
        reasons.append("symptom burden is high")
    elif symptom_burden >= 2:
        reasons.append("symptom burden is moderate")
    else:
        reasons.append("symptom burden is low")

    if mutation == 1:
        reasons.append("HTT mutation indicator is present")
    else:
        reasons.append("HTT mutation indicator is absent")

    reasons.append(f"predicted class id: {predicted_label}")
    return "; ".join(reasons)


def predict_single(
    cag_repeat_count: float,
    movement_symptoms: int,
    cognitive_decline: int,
    behavioral_changes: int,
    htt_gene_mutation: int,
) -> Dict:
    metadata = _load_metadata()
    model = load_model()

    input_df = pd.DataFrame(
        [
            {
                "cag_repeat_count": cag_repeat_count,
                "movement_symptoms": movement_symptoms,
                "cognitive_decline": cognitive_decline,
                "behavioral_changes": behavioral_changes,
                "htt_gene_mutation": htt_gene_mutation,
            }
        ]
    )

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0].tolist()

    result = {
        "predicted_label": prediction,
        "predicted_class": _label_name(prediction, metadata["label_map"]),
        "probabilities": {
            "Healthy": probabilities[0],
            "At Risk": probabilities[1],
            "Disease": probabilities[2],
        },
        "explanation": explain_prediction(input_df.iloc[0], prediction),
    }
    return result


def demo_predictions() -> List[Dict]:
    examples = [
        {
            "cag_repeat_count": 22,
            "movement_symptoms": 0,
            "cognitive_decline": 0,
            "behavioral_changes": 0,
            "htt_gene_mutation": 0,
        },
        {
            "cag_repeat_count": 31,
            "movement_symptoms": 1,
            "cognitive_decline": 1,
            "behavioral_changes": 1,
            "htt_gene_mutation": 1,
        },
        {
            "cag_repeat_count": 45,
            "movement_symptoms": 2,
            "cognitive_decline": 2,
            "behavioral_changes": 1,
            "htt_gene_mutation": 1,
        },
    ]

    outputs = []
    for row in examples:
        outputs.append(predict_single(**row))
    return outputs


if __name__ == "__main__":
    for i, prediction in enumerate(demo_predictions(), start=1):
        print(f"Example {i}")
        print(prediction)
        print("-" * 80)
