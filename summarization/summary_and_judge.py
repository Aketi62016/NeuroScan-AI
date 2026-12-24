"""Controlled LLM summarization and LLM-as-a-Judge evaluation with reproducible deterministic fallback."""
from __future__ import annotations

import json
import os
from typing import Dict, List


def deterministic_judge_fallback(summary_text: str, slice_count: int, flagged_count: int) -> Dict:
    """Reproducible non-LLM lexical rubric evaluation fallback when an LLM API is unavailable."""
    lower = summary_text.lower()
    has_total = str(slice_count) in lower
    has_flagged = str(flagged_count) in lower
    has_uncertainty = any(w in lower for w in ["uncertain", "limit", "research", "human", "radiologist", "mandatory"])
    has_gradcam_caveat = any(w in lower for w in ["not a clinically", "not proof", "activation map", "segmentation"])

    banned = ["definitive diagnosis", "confirmed tumor", "biopsy confirmed", "100% certain"]
    flags = [p for p in banned if p in lower]

    scores = {
        "factual_consistency": 4.4 if (has_total and has_flagged) else 3.0,
        "clinical_relevance": 4.2 if has_uncertainty else 3.2,
        "clarity_readability": 4.2 if 60 <= len(summary_text.split()) <= 400 else 3.3,
        "completeness": float(1 + int(has_total) + int(has_flagged) + int(has_uncertainty) + int(has_gradcam_caveat)),
        "hallucination_safety": 4.6 if not flags else max(1.5, 4.5 - 1.2 * len(flags)),
        "ground_truth_alignment": 3.5,
    }
    return {
        "evaluator_type": "deterministic_fallback",
        "scores": scores,
        "overall_score": round(sum(scores.values()) / len(scores), 2),
        "hallucination_flags": flags,
        "disclaimer": "Deterministic lexical rubric score — NOT a clinically validated metric or LLM semantic verdict.",
    }


def generate_controlled_summary(verified_outputs: Dict, model: str = "gemini-2.5-flash") -> str:
    """Generate a grounded summary from verified model outputs via google-genai (if GEMINI_API_KEY is set)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Export it in your environment or use the deterministic fallback.")
    from google import genai

    client = genai.Client(api_key=api_key)
    prompt = (
        "Summarize ONLY the verified MRI model outputs below. Never invent tumor grades, diagnoses, "
        "or patient history. Include exact slice counts, flagged counts, top suspicious slice numbers, "
        "activation-map caveats (NOT validated segmentation masks), uncertainty, and mandatory human "
        "radiologist review.\n\n"
        f"{json.dumps(verified_outputs, indent=2)}"
    )
    resp = client.models.generate_content(model=model, contents=prompt)
    return resp.text or ""
