# Lung Fibrosis Detection Website — Implementation Authority Map

> Compiled from: research papers (PMC, Nature, Frontiers, Oxford Academic), Kaggle, GitHub, FDA clearance records, and web best practices.
> Hardware constraint: **RTX 3050, 6GB VRAM** — all model/training choices are scoped to this budget.

---

## 1. Problem Definition

**Target disease:** Pulmonary / Idiopathic Pulmonary Fibrosis (IPF) — scarring of lung tissue detected via CT scans.

**Task types:**
| Task | Description |
|------|-------------|
| Binary classification | Fibrosis present / not present |
| Multiclass ILD subtype | IPF, NSIP, HP, COP, etc. |
| Severity / progression | Predict FVC (Forced Vital Capacity) decline over time |
| Segmentation (optional) | Highlight honeycombing / ground-glass opacity regions |

**Input modalities:**
- High-Resolution CT (HRCT) — gold standard (DICOM format)
- Chest X-ray — lower resolution, faster screening
- Clinical tabular data (age, sex, smoking status, FVC baseline) for hybrid models

---

## 2. Datasets

| Dataset | Source | Notes |
|---------|--------|-------|
| OSIC Pulmonary Fibrosis Progression | [Kaggle](https://www.kaggle.com/competitions/osic-pulmonary-fibrosis-progression) | CT scans + FVC measurements, multi-visit |
| OSIC Cloud Repository | [osicild.org](https://osicild.org/) | 20,000+ HRCT scans, largest ILD database globally |
| ChestX-ray14 (NIH) | NIH / Kaggle | 14 disease labels including fibrosis; X-ray only |
| Pulmonary Fibrosis (Kaggle) | [Kaggle](https://www.kaggle.com/datasets/agsam23/pulmonary-fibrosis) | Small open dataset for prototyping |
| ILD DB (Zurich) | Public research | Annotated ILD patterns per slice |

**Download tip:** Use Kaggle API (`kaggle competitions download -c osic-pulmonary-fibrosis-progression`). You must accept competition rules on the Kaggle website before the CLI download will work.

---

## 3. Model Architecture Recommendations (6GB VRAM Safe)

### Tier 1 — Best for your hardware (train + infer on RTX 3050)

| Model | Why Use | VRAM (train, bs=8) | Accuracy on ILD |
|-------|---------|---------------------|-----------------|
| **EfficientNet-B0** | Tiny (~5.3M params), pretrained, fast | ~1.5GB | Good baseline |
| **EfficientNet-B3** | Best accuracy/size tradeoff | ~2.5GB | Strong (~91–95%) |
| **MobileNetV2 (fine-tuned)** | 96.97% on CXR multiclass, very light | ~1GB | Good for X-ray |
| **Fibrosis-Net (DarwinAI)** | Purpose-built for CT fibrosis, open-source (repo dormant since 2021; DarwinAI acquired by Apple Jan 2024) | ~2GB | Tailored |

### Tier 2 — Use only for inference (don't train on 6GB)

| Model | Notes |
|-------|-------|
| EfficientNet-B7 | Too heavy to train, OK for inference at fp16 |
| FibroVit (ViT-based) | Vision Transformer, paper: PMC10666764 |
| Swin Transformer (tiny) | 28M params, fine-tune only last layers |

### Training tricks for 6GB VRAM:
```
- Mixed precision: torch.cuda.amp (fp16)
- Gradient checkpointing: model.gradient_checkpointing_enable()
- Batch size: 4–8 (use gradient accumulation steps=4 to simulate bs=32)
- Image size: 224×224 (not 512) during training
- Freeze backbone, train head first → then unfreeze top N layers
- Use AdamW + OneCycleLR scheduler
```

### Reference implementation:
- [DarwinAI FibrosisNet](https://github.com/darwinai/FibrosisNet) — PyTorch, open source (⚠️ repo dormant since 2021, DarwinAI acquired by Apple Jan 2024 — verify availability before depending on it)
- [Fibrosis-Net paper](https://www.frontiersin.org/articles/10.3389/frai.2021.764047/full)

---

## 4. Data Preprocessing Pipeline

### CT Scan / DICOM Pipeline:
```
1. Load DICOM → pydicom
2. Sort slices by InstanceNumber metadata
3. Convert to Hounsfield Units (HU): pixel_array * slope + intercept
4. Lung window: clip HU to [-1350, 150] (W:1500 / L:-600, standard lung window)
5. Lung segmentation:
   - Threshold HU < -300 (air region)
   - scikit-image: clear_border() to remove body-air border
   - Label connected components, keep 2 largest (left/right lung)
6. Resize to 224×224 per slice
7. Normalize to [0, 1] float32
8. Select representative slices (middle 10-20 per patient) OR 3D volume
```

### Libraries:
```
pydicom          # DICOM I/O
SimpleITK        # Advanced CT preprocessing
scikit-image     # Segmentation utilities
numpy / scipy    # Array ops
albumentations   # Augmentation (rotation, flip, brightness)
```

### Augmentation (training only):
```python
### Training augmentation:
train_aug = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.3),
    A.GaussNoise(p=0.2),
    A.RandomBrightnessContrast(p=0.3),
])

### Shared normalization (apply to both train and val):
normalize = A.Compose([
    A.Normalize(mean=0.5, std=0.5),
])
```

---

## 5. Explainability — Grad-CAM

Every prediction must show **why** the model decided what it did. This is critical for medical trust.

```python
# grad-cam package (module import: pytorch_grad_cam, repo: jacobgil/pytorch-grad-cam)
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

cam = GradCAM(model=model, target_layers=[model.features[-1]])
grayscale_cam = cam(input_tensor=input_tensor)
visualization = show_cam_on_image(rgb_img, grayscale_cam[0])
```

- Overlay heatmap on original CT slice
- Highlight regions that drove classification (honeycombing, GGO patterns)
- Return heatmap image alongside prediction to frontend

**Papers:** [Scientific Reports 2025](https://www.nature.com/articles/s41598-025-97645-5), [PMC8236074](https://pmc.ncbi.nlm.nih.gov/articles/PMC8236074/)

---

## 6. Backend — FastAPI (Recommended)

**Why FastAPI over Flask/Django:**
- Async by default → handles slow model inference without blocking
- Auto Swagger docs at `/docs`
- Used by healthcare companies (Microsoft, Netflix)
- Best for ML API serving in 2025

### Core API endpoints:
```
POST /upload          → Accept DICOM or JPG/PNG CT slice
POST /predict         → Run model inference, return class + confidence
GET  /heatmap/{id}    → Return Grad-CAM overlay image
GET  /report/{id}     → Generate PDF/HTML summary report
GET  /health          → Health check
```

### Tech stack:
```
FastAPI              # API framework
uvicorn              # ASGI server
torch + torchvision  # Model runtime
pydicom / SimpleITK  # DICOM parsing
Pillow               # Image processing
python-multipart     # File upload support
reportlab / fpdf2    # PDF report generation
redis + celery       # Queue inference tasks (required on 6GB VRAM to prevent OOM from concurrent requests)
```

### CORS (required for Next.js frontend):
```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev server
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### Model serving tips:
```python
# Load model once at startup using lifespan (on_event is deprecated)
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_efficientnet_b3("weights/best.pth")
    app.state.model.eval()
    yield

app = FastAPI(lifespan=lifespan)
```

---

## 7. Frontend

### Recommended stack:
```
Next.js 16 (App Router)   # React framework, SSR + client
Tailwind CSS              # Utility styling
shadcn/ui                 # Pre-built accessible components
cornerstone.js / dwv      # DICOM in-browser rendering
react-dropzone            # Drag & drop file upload
```

### Key UI pages:
```
/                  → Landing + hero + how it works
/upload            → Drag-drop DICOM/image upload
/results/{id}      → Prediction card + Grad-CAM heatmap + report
/about             → Model info, disclaimer, dataset credits
```

### DICOM viewer libraries:
- **dwv-react** — [github.com/ivmartel/dwv-react](https://github.com/ivmartel/dwv-react)
- **OHIF Viewer** — [github.com/OHIF/Viewers](https://github.com/OHIF/Viewers) (enterprise-grade, v3)
- **cornerstone.js** — lightweight, widely used

### UX best practices (from FDA-cleared tools like Fibresolve):
- Show confidence score as a gauge/bar (not just %)
- Overlay Grad-CAM on scan slice, togglable
- Always show a disclaimer: "For research/educational use only. Not a clinical tool."
- Support DICOM and PNG/JPG fallback
- Processing time indicator (target < 30 seconds like ScreenDx's 27.6s average)

---

## 8. Full System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FRONTEND (Next.js)                   │
│   Upload → DICOM Viewer → Results → Heatmap → PDF Report    │
└──────────────────────────┬──────────────────────────────────┘
                           │ REST API (JSON + multipart)
┌──────────────────────────▼──────────────────────────────────┐
│                     BACKEND (FastAPI)                        │
│  /upload → preprocess → queue → predict → Grad-CAM → store  │
└──────────┬──────────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────────┐
│               ML INFERENCE (PyTorch)                         │
│  EfficientNet-B3 (fp16) → softmax → class + confidence      │
│  Grad-CAM → heatmap overlay                                  │
└──────────┬──────────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────────┐
│              STORAGE                                         │
│  Local disk (dev) / S3-compatible (prod)                     │
│  SQLite (dev) / PostgreSQL (prod)                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 9. Implementation Phases

### Phase 1 — Data & Model (Week 1–2)
- [ ] Download OSIC Kaggle dataset
- [ ] Build DICOM preprocessing pipeline (pydicom + scikit-image)
- [ ] Load pretrained EfficientNet-B3 from `timm`
- [ ] Fine-tune on fibrosis classification with fp16 + gradient accumulation
- [ ] Implement Grad-CAM with `grad-cam`
- [ ] Validate: target ≥85% accuracy on validation split

### Phase 2 — Backend API (Week 2–3)
- [ ] FastAPI project scaffold
- [ ] `/upload` endpoint: accept DICOM or image, preprocess
- [ ] `/predict` endpoint: run model, return prediction + confidence
- [ ] `/heatmap` endpoint: return Grad-CAM overlay
- [ ] PDF report generation (fpdf2 or reportlab)
- [ ] Basic auth or API key protection

### Phase 3 — Frontend (Week 3–4)
- [ ] Next.js app with Tailwind + shadcn/ui
- [ ] Drag-drop upload (react-dropzone)
- [ ] DICOM viewer (dwv-react or cornerstone.js)
- [ ] Results page: prediction card + heatmap toggle
- [ ] PDF download button
- [ ] Disclaimer banner

### Phase 4 — Integration & Polish (Week 4–5)
- [ ] End-to-end test: upload DICOM → view prediction → download report
- [ ] Loading states, error handling
- [ ] Mobile responsive design
- [ ] Docker Compose for full stack
- [ ] README + demo screenshots

---

## 10. Key Libraries & References

### Python (Backend/ML):
```
torch torchvision timm          # Deep learning
pydicom SimpleITK               # DICOM I/O
scikit-image opencv-python      # Preprocessing
albumentations                  # Augmentation
grad-cam                        # Explainability
fastapi uvicorn python-multipart
fpdf2                           # PDF reports
```

### JavaScript (Frontend):
```
next react tailwindcss
@ohif/viewer / dwv              # DICOM viewer
react-dropzone                  # File upload
```

### Model Hub:
```python
import timm
model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=2)
```

---

## 11. Benchmarks & Targets

| Metric | Target | Reference |
|--------|--------|-----------|
| Validation accuracy | ≥ 85% | MobileNetV2: 91.6%, FineTuned: 96.97% |
| Inference time | < 5s per slice | ScreenDx: 27.6s full scan |
| Grad-CAM overlay | Real-time | grad-cam package |
| VRAM at inference | < 2GB | EfficientNet-B3 fp16 |
| VRAM at training | < 5.5GB | fp16 + bs=4 + grad accumulation |

---

## 12. Important Papers

| Paper | Key Finding |
|-------|-------------|
| [Fibrosis-Net (Frontiers 2021)](https://www.frontiersin.org/articles/10.3389/frai.2021.764047/full) | Custom CNN for CT fibrosis, open-source weights |
| [FibroVit (PMC 2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10666764/) | ViT-based framework, surpasses CNN |
| [Deep Learning ILD Classification (PMC 2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9799281/) | 73.3% accuracy vs 70.7% radiologist |
| [MobileNetV2 Lung Disease (PubMed 2023)](https://pubmed.ncbi.nlm.nih.gov/36805218/) | 96.97% accuracy, very lightweight |
| [Grad-CAM Lung Cancer (Nature 2025)](https://www.nature.com/articles/s41598-025-97645-5) | Explainable AI with Grad-CAM |
| ~~CALIPER CT Quantification~~ | ⚠️ Previously cited PMC9799281, which is the same paper as "Deep Learning ILD Classification" above — needs correct citation |

---

## 13. FDA-Cleared Competitors (Reference)

| Product | Company | Status | Notes |
|---------|---------|--------|-------|
| **Fibresolve** | IMVARIA | FDA authorized 2024 | First AI tool for IPF, ~91% sensitivity |
| **ScreenDx** | IMVARIA | FDA cleared 2025 | 91.3% sens / 95.1% spec, 27.6s processing |
| **Brainomix e-Lung** | Brainomix | CE marked | Identifies decline risk in fibrosis patients |

> Your project = educational/research prototype. Always display: **"Not for clinical diagnosis."**

---

## 14. Disclaimers & Ethics

- Display a clear disclaimer on every page: *"This tool is for research and educational purposes only. It is NOT a substitute for professional medical diagnosis."*
- Do not store patient data without consent + encryption
- De-identify all uploaded scans — strip DICOM tags: PatientName, PatientID, PatientBirthDate, InstitutionName, ReferringPhysicianName (see DICOM PS3.15 Annex E for full de-identification profile)
- Cite datasets and model sources in your About page
- HIPAA compliance is required for any real clinical deployment (out of scope for a student project)

---

*Last updated: 2026-04-02 | Audited & corrected: 2026-04-02 | Compiled from PMC, Frontiers, Kaggle, GitHub, FDA records, and web research*
