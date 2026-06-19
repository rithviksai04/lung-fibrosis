# Lung Fibrosis Detection

Binary classifier (Fibrosis vs Normal) using EfficientNet-B3 on NIH ChestX-ray14. Full-stack web app with Grad-CAM explainability and PDF reports.

**Research and educational use only. Not validated for clinical diagnosis.**

## Architecture

```
Frontend (Next.js 16)  →  Backend (FastAPI)  →  EfficientNet-B3 (PyTorch)
     :3000                    :8000                 fp16 inference
                                ↓
                          Grad-CAM heatmap
                          PDF report gen
```

## Quick Start

### Local (recommended for development)

```bash
# 1. Train the model (requires GPU + dataset)
cd ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py     # downloads ChestX-ray14 (~42GB)
python prepare_data.py      # splits into train/val/test
python train.py             # ~10 min on RTX 3050

# 2. Start everything
cd ..
./start.sh
```

Backend: http://localhost:8000/docs | Frontend: http://localhost:3000

### Docker

```bash
cp .env.example .env
# Edit .env with your values
docker compose up --build
```

## Project Structure

```
backend/           FastAPI inference server
  app/
    main.py        App entry, lifespan model loading, health checks
    config.py      Pydantic settings (env-backed)
    routers/       /upload, /predict, /heatmap/{id}, /report/{id}
    services/      preprocessing, inference, gradcam, report gen, storage
  weights/         Model weights (gitignored, baked into Docker image)
  Dockerfile

frontend/          Next.js 16 App Router
  src/app/         Pages: home, upload, results/[id]
  src/lib/         API helpers, backend proxy
  Dockerfile

ml/                Training pipeline
  download_data.py Kaggle dataset download
  prepare_data.py  Patient-level train/val/test split
  dataset.py       PyTorch Dataset + albumentations augmentations
  model.py         EfficientNet-B3 (timm) with freeze/unfreeze
  train.py         2-phase transfer learning + threshold tuning
  evaluate.py      Metrics, confusion matrix, ROC curve
```

## Model Details

| | |
|---|---|
| Architecture | EfficientNet-B3 (10.7M params) |
| Dataset | NIH ChestX-ray14 — 1,686 fibrosis + 5,058 normal |
| Training | Frozen head (10 epochs) → Fine-tune top 2 blocks (30 epochs) |
| Regularization | Mixup, CLAHE, label smoothing, head dropout, grad clipping |
| Inference | fp16, channels_last, ~50ms/image on RTX 3050 |
| Val Accuracy | ~78-80% |

## Environment Variables

See [`.env.example`](.env.example) for all options. Key ones:

| Variable | Required | Description |
|---|---|---|
| `LUNG_FIBROSIS_API_KEY` | Production | Shared API key for authenticated requests |
| `LUNG_FIBROSIS_FRONTEND_ORIGINS` | Production | CORS allowed origins |
| `NEXT_PUBLIC_API_URL` | Always | Backend URL visible to browser |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/upload` | Upload DICOM/PNG/JPG, returns scan_id + token |
| `POST` | `/predict` | Run inference, returns class + confidence |
| `GET` | `/heatmap/{id}` | Grad-CAM overlay PNG |
| `GET` | `/report/{id}` | PDF summary report |
| `GET` | `/health/ready` | Readiness probe |

## AWS Deployment

See [`deploy/README.md`](deploy/README.md) for ECS/EC2 deployment guide.

## License

Research use only. The NIH ChestX-ray14 dataset has its own [terms of use](https://nihcc.app.box.com/v/ChestXray-NIHCC).
