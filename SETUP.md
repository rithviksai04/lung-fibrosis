# Lung Fibrosis Detection — Setup Guide

Binary classifier (Fibrosis vs Normal) using EfficientNet-B3 on NIH ChestX-ray14.

Dataset lives at `~/datasets/chest-xray14/` so other projects (e.g. pneumonia) can
reuse it without re-downloading.

---

## Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA (RTX 3050 6GB or better)
- Node.js 20+
- ~50GB free disk space (42GB dataset + training artifacts)
- Kaggle account

---

## Step 1: Kaggle API Key (one-time)

Go to https://www.kaggle.com/settings, click "Create New Token", it downloads kaggle.json.

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

---

## Step 2: Python Environment

```bash
cd ~/Lung-Phribosis/ml
python3 -m venv .venv
source .venv/bin/activate
pip install kaggle torch torchvision timm albumentations opencv-python-headless \
  scikit-learn scikit-image scipy matplotlib tqdm pandas Pillow pydicom \
  grad-cam numpy
```

---

## Step 3: Download Dataset (~42GB, one-time)

```bash
# Downloads to ~/datasets/chest-xray14/ (shared across projects)
python download_data.py

# If download_data.py gives issues, manual method:
kaggle datasets download -d nih-chest-xrays/data -p ~/datasets/chest-xray14
cd ~/datasets/chest-xray14
7z x *.zip -oimages_full -y
mkdir -p images
find images_full -name "*.png" -exec mv {} images/ \;
find images_full -name "Data_Entry_2017*.csv" -exec cp {} . \;
rm -rf images_full *.zip
cd ~/Lung-Phribosis/ml
```

Verify: `ls ~/datasets/chest-xray14/images/ | wc -l` should show ~112,120.

---

## Step 4: Prepare Train/Val/Test Splits

```bash
cd ~/Lung-Phribosis/ml
source .venv/bin/activate
python prepare_data.py
```

This filters fibrosis + normal images only, balances classes (2:1 normal:fibrosis),
splits by patient (no data leakage), and resizes to 224x224.

Output: `ml/data/processed/{train,val,test}/{fibrosis,normal}/`

---

## Step 5: Train

```bash
python train.py
```

- Phase 1: Frozen backbone, trains classifier head (5 epochs)
- Phase 2: Fine-tunes top layers with early stopping (15 epochs max)
- Uses fp16 mixed precision + gradient accumulation to fit in 6GB VRAM
- Saves `best.pth` to `backend/weights/`

---

## Step 6: Evaluate (optional)

```bash
python evaluate.py --weights ../backend/weights/best.pth --data-dir data/processed/test
```

Outputs: accuracy, balanced accuracy, ROC-AUC, confusion matrix, ROC curve.

---

## Step 7: Start Backend

```bash
cd ~/Lung-Phribosis/backend
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

---

## Step 8: Start Frontend

```bash
cd ~/Lung-Phribosis/frontend
npm install
npm run dev
```

Open: http://localhost:3000

---

## Step 9: Test

1. Go to http://localhost:3000
2. Click "Upload an Image"
3. Upload a chest X-ray (PNG/JPG) or DICOM
4. View prediction + confidence + Grad-CAM heatmap
5. Download PDF report

---

## Docker Alternative (Steps 7-8)

```bash
cd ~/Lung-Phribosis
docker compose up --build
```

---

## Future: Pneumonia Project

The dataset at `~/datasets/chest-xray14/` contains Pneumonia labels too (~1,431 images).
Create a **separate repo** for pneumonia detection — it reads from the same shared dataset,
has its own `prepare_data.py` (filtering for Pneumonia instead of Fibrosis), its own model
weights, and its own frontend. No code is shared, no interference.
