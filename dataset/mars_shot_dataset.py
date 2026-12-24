"""Mars-Shot-X-Dataset loader, SHA-256 deduplicator, and PyTorch Dataset."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_and_index(root_dir: str | Path) -> Tuple[List[Dict], int]:
    """Index only real folder-labeled images under Training/{class}/*.jpg and detect duplicates."""
    train_root = Path(root_dir) / "Training"
    if not train_root.exists():
        raise FileNotFoundError(f"Expected Training/ folder under {root_dir}")

    seen_hashes: set[str] = set()
    duplicates = 0
    records: List[Dict] = []

    for cls in CLASSES:
        cls_dir = train_root / cls
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.glob("*.jpg")):
            digest = sha256_file(img_path)
            if digest in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(digest)
            records.append(
                {
                    "path": str(img_path),
                    "label": cls,
                    "label_idx": CLASS_TO_IDX[cls],
                    "is_abnormal": cls != "notumor",
                    "sha256": digest,
                }
            )
    return records, duplicates


class MarsShotMRIDataset(Dataset):
    """PyTorch Dataset returning (tensor, class_index, metadata_dict)."""

    def __init__(self, records: List[Dict], transform=None):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img = Image.open(rec["path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, rec["label_idx"], rec
