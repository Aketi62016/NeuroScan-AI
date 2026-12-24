"""Human-in-the-loop radiologist review persistence store."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

DEFAULT_STORE = Path("outputs/radiologist_reviews.json")


def load_reviews(store_path: Path = DEFAULT_STORE) -> List[Dict]:
    if not store_path.exists():
        return []
    return json.loads(store_path.read_text())


def save_review(
    study_id: str,
    reviewer_name: str,
    final_decision: str,
    clinical_notes: str,
    slice_decisions: Dict[str, Dict],
    status: str = "in_review",
    store_path: Path = DEFAULT_STORE,
) -> Dict:
    reviews = load_reviews(store_path)
    now = datetime.now(timezone.utc).isoformat()
    record = {
        "id": f"rev-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
        "studyId": study_id,
        "reviewerName": reviewer_name,
        "finalDecision": final_decision,
        "clinicalNotes": clinical_notes,
        "sliceDecisions": slice_decisions,
        "status": "completed" if status == "completed" else "in_review",
        "updatedAt": now,
    }
    reviews = [r for r in reviews if r.get("studyId") != study_id]
    reviews.insert(0, record)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(reviews, indent=2))
    return record
