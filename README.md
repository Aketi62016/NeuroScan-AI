# NeuroScan AI — Brain MRI Analysis & Radiologist Decision Support

NeuroScan AI is a research-oriented clinical decision-support prototype built strictly on the official **Mars-Shot-X-Dataset** (`https://github.com/Sanvitha174/Mars-Shot-X-Dataset-/tree/main`). It combines a live full-stack web dashboard (React + TypeScript + Express + server-side Gemini API) with a companion modular Python / PyTorch / Grad-CAM / Streamlit codebase.

> **Responsible AI Notice:** NeuroScan AI is **not** a clinical diagnostic system and is **not** approved for autonomous medical decisions. All AI outputs, activation heatmaps, and summaries require mandatory human radiologist review.

## 1. Official Dataset Audit (`Sanvitha174/Mars-Shot-X-Dataset-`)

Direct repository inspection verified:
- **Total images:** `5,712` standalone 2D JPEG (`.jpg`) slices under `Training/`
- **Classes:**
  - `glioma`: `1,321` images (`Tr-gl_*`: 1,311, `Tr-glTr_*`: 10)
  - `meningioma`: `1,339` images (`Tr-me_*`: 1,329, `Tr-meTr_*`: 10)
  - `notumor`: `1,595` images (`Tr-no_*`: 1,585, `Tr-noTr_*`: 10)
  - `pituitary`: `1,457` images (`Tr-pi_*`: 1,447, `Tr-piTr_*`: 10)
- **Structural limitations found:**
  - No official `Testing/` folder, no README, no patient IDs, no DICOM/NIfTI 3D volume metadata, and no tumor segmentation masks.
  - `148` duplicate git-blob SHA entries exist across the full 5,712-image repository.

## 2. Live Cohort & Reproducible Baseline Results

A stratified cohort of **240 real JPEG slices** (180 train / 60 held-out val) was fetched directly from GitHub with **0 cross-split SHA-256 overlap**.

Reproducible descriptor baseline (`scripts/trainBaseline.ts` → `outputs/baseline_model_weights.json`, `outputs/evaluation_report.json`):
- **4-Class Held-Out Validation Accuracy:** `76.7%` (Macro F1: `76.8%`, Macro OvR ROC-AUC: `0.914`)
- **Binary Abnormal Slice Triage (`notumor` vs abnormal @ threshold `0.50`):**
  - **Accuracy:** `91.7%` (`55 / 60`)
  - **Sensitivity (Recall):** `95.6%` (`43 / 45`)
  - **Specificity:** `80.0%` (`12 / 15`)
  - **ROC-AUC:** `0.948`
  - **Confusion:** `TP = 43`, `FP = 3`, `TN = 12`, `FN = 2`

## 3. Running the Live Full-Stack Dashboard

```bash
npm install
npx tsx scripts/trainBaseline.ts   # optional: retrain & regenerate outputs/*.json
npm run dev                        # starts Express + Vite on http://localhost:3000
```

## 4. Running the Companion Modular Python Pipeline

```bash
pip install -r requirements.txt
python -m training.train_model --data-dir /path/to/Mars-Shot-X-Dataset- --arch efficientnet_b0 --epochs 15
streamlit run dashboard/streamlit_app.py
pytest tests/
```

## 5. Project Structure

- `server.ts`, `server/imaging.ts`, `server/gemini.ts` — Full-stack API, JPEG preprocessing, descriptor extraction, saliency activation mapping, Gemini Vision check, controlled summarization, LLM-as-a-Judge, and review persistence.
- `src/` — Radiologist dashboard (`Overview`, `Upload & Intake`, `Slice Viewer`, `AI Findings`, `Radiologist Review`, `Model Evaluation`, `Dataset & Limits`).
- `dataset/`, `preprocessing/`, `models/`, `training/`, `evaluation/`, `explainability/`, `summarization/`, `radiologist_review/`, `dashboard/`, `tests/` — Modular Python research implementation.
- `outputs/` — Saved real model weights, evaluation JSON reports, persisted radiologist reviews, and LLM-as-a-Judge audit history.
