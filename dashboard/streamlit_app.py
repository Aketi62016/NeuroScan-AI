"""Companion Streamlit dashboard for offline Python/PyTorch execution of NeuroScan AI."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="NeuroScan AI — Research Dashboard", layout="wide")
st.title("NeuroScan AI — Brain MRI Decision Support")
st.caption("Research prototype trained strictly on Mars-Shot-X-Dataset. Human radiologist review is mandatory.")

eval_path = Path("outputs/evaluation_report.json")
if eval_path.exists():
    report = json.loads(eval_path.read_text())
    mc = report["multiclassMetrics"]
    bn = report["binaryAbnormalMetrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Binary Abnormal AUC", f"{bn['rocAuc']:.3f}")
    c2.metric("Sensitivity", f"{bn['recallSensitivity'] * 100:.1f}%")
    c3.metric("Specificity", f"{bn['specificity'] * 100:.1f}%")
    c4.metric("4-Class Val Accuracy", f"{mc['accuracy'] * 100:.1f}%")

    st.subheader("Confusion Matrix (Held-Out Validation Cohort)")
    st.json(report["confusionMatrix"])

    st.subheader("False Negatives Requiring Human Review")
    for fn in report.get("falseNegatives", []):
        st.write(f"- {fn['filename']} (True: {fn['groundTruth']}, Anomaly Score: {fn['anomalyScore']:.2f})")
else:
    st.info("Run `npx tsx scripts/trainBaseline.ts` or `python -m training.train_model` to generate evaluation metrics.")
