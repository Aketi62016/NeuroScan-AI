"""Unit tests for NeuroScan AI evaluation metrics, fallback judge, and review persistence."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluation.evaluate_model import compute_metrics
from radiologist_review.review_store import load_reviews, save_review
from summarization.summary_and_judge import deterministic_judge_fallback


def test_compute_metrics_shape():
    y_true = [0, 1, 2, 3, 0, 2]
    probs = np.array(
        [
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.7, 0.1, 0.1],
            [0.05, 0.05, 0.85, 0.05],
            [0.05, 0.05, 0.1, 0.8],
            [0.6, 0.2, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
        ]
    )
    report = compute_metrics(y_true, probs, ["glioma", "meningioma", "notumor", "pituitary"])
    assert report["multiclass"]["accuracy"] == 1.0
    assert report["binary_abnormal"]["roc_auc"] == 1.0


def test_deterministic_judge_flags_overclaim():
    text = "Analysed 6 slices with 2 flagged. This is a definitive diagnosis."
    out = deterministic_judge_fallback(text, slice_count=6, flagged_count=2)
    assert len(out["hallucination_flags"]) >= 1


def test_review_store_roundtrip(tmp_path: Path):
    store = tmp_path / "reviews.json"
    save_review(
        study_id="stack-1",
        reviewer_name="Dr. Test",
        final_decision="Agree — Abnormal Findings Present",
        clinical_notes="Verified focal hyperintensity.",
        slice_decisions={"s1": {"action": "accepted"}},
        status="completed",
        store_path=store,
    )
    loaded = load_reviews(store)
    assert len(loaded) == 1
    assert loaded[0]["status"] == "completed"
