"""Reproducible PyTorch training loop for Mars-Shot-X-Dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

from dataset.mars_shot_dataset import CLASSES, MarsShotMRIDataset, audit_and_index
from models.architectures import build_classifier
from preprocessing.mri_preprocess import get_eval_transforms, get_train_transforms


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records, duplicates = audit_and_index(args.data_dir)
    print(f"Indexed {len(records)} unique MRI slices ({duplicates} exact SHA-256 duplicates excluded).")

    labels = [r["label_idx"] for r in records]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(records, labels))

    train_ds = MarsShotMRIDataset([records[i] for i in train_idx], transform=get_train_transforms())
    val_ds = MarsShotMRIDataset([records[i] for i in val_idx], transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_classifier(arch=args.arch, num_classes=len(CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, targets, _ in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * imgs.size(0)
            tr_correct += (logits.argmax(1) == targets).sum().item()
            tr_total += imgs.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, targets, _ in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                logits = model(imgs)
                loss = criterion(logits, targets)
                va_loss += loss.item() * imgs.size(0)
                va_correct += (logits.argmax(1) == targets).sum().item()
                va_total += imgs.size(0)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss / tr_total, 4),
            "val_loss": round(va_loss / va_total, 4),
            "train_acc": round(tr_correct / tr_total, 4),
            "val_acc": round(va_correct / va_total, 4),
        }
        history.append(row)
        print(row)

        if row["val_acc"] > best_acc:
            best_acc = row["val_acc"]
            torch.save(model.state_dict(), out_dir / f"best_{args.arch}.pt")

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="outputs")
    train(p.parse_args())
