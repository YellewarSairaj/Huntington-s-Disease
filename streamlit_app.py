import json
from pathlib import Path
import sys

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from predict import predict_single  # noqa: E402


st.set_page_config(page_title="Huntington's Disease Risk Predictor", layout="centered")

st.title("Huntington's Disease Prediction")
st.caption("Educational prototype using genetic and clinical features")

with st.form("prediction_form"):
    cag = st.number_input("CAG Repeat Count", min_value=10, max_value=80, value=30)
    movement = st.selectbox("Movement Symptoms", [0, 1, 2], index=0)
    cognitive = st.selectbox("Cognitive Decline", [0, 1, 2], index=0)
    behavioral = st.selectbox("Behavioral Changes", [0, 1, 2], index=0)
    mutation = st.selectbox("HTT Gene Mutation", [0, 1], index=0)

    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        result = predict_single(
            cag_repeat_count=float(cag),
            movement_symptoms=int(movement),
            cognitive_decline=int(cognitive),
            behavioral_changes=int(behavioral),
            htt_gene_mutation=int(mutation),
        )

        st.subheader("Prediction")
        st.write(f"Class: **{result['predicted_class']}** (label={result['predicted_label']})")

        st.subheader("Probabilities")
        st.json(result["probabilities"])

        st.subheader("Clinical Context Explanation")
        st.write(result["explanation"])

    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run training first: python src/hd_pipeline.py")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")

st.markdown("---")
st.markdown(
    "This app is for research/education and not a standalone clinical diagnosis tool."
)
