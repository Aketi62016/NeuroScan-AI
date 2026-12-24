# NeuroScan AI — Brain MRI Classification Setup & API Guide

NeuroScan AI is an educational and research **brain MRI classification system** using the existing **Mars-Shot-X-Dataset** (`glioma`, `meningioma`, `notumor`, `pituitary`). It uses **zero external generative AI APIs** (no Gemini, no ChatGPT) and includes **no tumor segmentation**.

---

## 1. Inspected Dataset Summary

- **Source:** `https://github.com/Sanvitha174/Mars-Shot-X-Dataset-/tree/main`
- **Total images:** `5,712` `.jpg` images across 4 folders (`glioma`: 1,321 · `meningioma`: 1,339 · `notumor`: 1,595 · `pituitary`: 1,457)
- **Duplicates detected:** `148` duplicate git-blob SHAs in full repo
- **Patient IDs:** None provided (exact SHA-256 deduplication is enforced across splits)
- **Official test split:** None provided
- **Stratified local cohort:** `240` images (`180` train, `60` held-out validation/test, `0` cross-split SHA-256 overlap)

---

## 2. Current Model & Configuration Status

| Component | Status | Action Needed |
| --- | --- | --- |
| Mars-Shot-X baseline classifier (`outputs/baseline_model_weights.json`) | Trained & Live (`60` held-out images) | Ready immediately |
| PyTorch CNN weights (`outputs/cnn_best.pt`) | Not yet trained in this container (no PyTorch/GPU) | Train via `notebooks/NeuroScan_CNN_Training.ipynb` |
| MRI-vs-Non-MRI validator (`outputs/mri_validator.pt`) | Optional; heuristic validation active | Rejects color photos, selfies, documents & corrupted files |
| `NEUROSCAN_API_KEY` | Configure locally in `.env` | Generate securely below (never commit) |

---

## 3. Generate & Configure `NEUROSCAN_API_KEY` Securely

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
cp .env.example .env
```
Paste the secret into `NEUROSCAN_API_KEY=` in `.env`. Never hardcode the key, never prefix it with `VITE_`, and never commit `.env`.

In production deployments, serve both the web app and FastAPI backend over **HTTPS**.

---

## 4. Starting Backend & Frontend

### Python FastAPI Backend
```bash
pip install -r requirements.txt
export NEUROSCAN_API_KEY="your_generated_secret_here"
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
OpenAPI documentation: `http://127.0.0.1:8000/docs`.

### Frontend + Server-Side Proxy
```bash
npm install
npm run dev
```
Open `http://localhost:3000`.

---

## 5. FastAPI Endpoints

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Liveness and CNN checkpoint flag |
| `GET` | `/api/v1/status` | Public | CNN checkpoint info and saved metrics |
| `GET` | `/api/v1/metrics` | Public | Saved evaluation JSON report |
| `POST` | `/api/v1/validate` | `X-API-Key` | Validates format, quality, MRI plausibility & returns preprocessed PNG |
| `POST` | `/api/v1/classify` | `X-API-Key` | Runs trained PyTorch CNN + Grad-CAM |
| `POST` | `/api/v1/analyze` | `X-API-Key` | Combined Validate → Preprocess → Classify → Grad-CAM |

---

## 6. Train the PyTorch CNN (Google Colab GPU)

1. Open `notebooks/NeuroScan_CNN_Training.ipynb` in Google Colab with a GPU runtime.
2. Run all cells — trains **EfficientNet-B0** (or **ResNet-18**) on SHA-256 deduplicated Mars-Shot-X splits.
3. Download `cnn_best.pt` and `cnn_eval_report.json` into `outputs/`.
4. Start the FastAPI backend with `NEUROSCAN_API_KEY` set — NeuroScan AI automatically proxies requests to your trained CNN and generates genuine Grad-CAM heatmaps.

Run backend tests anytime with:
```bash
pytest tests/test_api_connection.py -v
```
