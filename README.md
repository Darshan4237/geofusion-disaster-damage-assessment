# GeoFusion — Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images

GeoFusion is a multimodal deep learning research project and full-stack web demonstration that combines **street-level** and **satellite** imagery to classify post-disaster structural damage into three severity classes: **Minor Damage**, **Moderate Damage**, and **Severe Damage**.

Built on the **CVIAN** dataset (`4,121` matched image pairs; sequence-disjoint split of `3,283` training and `838` held-out test pairs), the selected **Adaptive Swin-Tiny** fusion model achieves **73.75% test accuracy** and **73.70% Macro-F1** with learned modality reliability weights (`60.12%` street / `39.88%` satellite average).

---

## Key Features

- **Full-Stack Web Application (`geofusion_app/`)**:
  - Account registration, login, scrypt password hashing, HTTP-only SameSite sessions, CSRF protection, and SQLite persistence.
  - Automatic **CLAHE** preprocessing (`clipLimit=2.0`, `8×8` grid on LAB lightness) and `224×224` ImageNet normalization.
  - Live **Adaptive Swin-Tiny** inference with per-class scores, street/satellite contribution weights, and **Grad-CAM** visual explanations.
  - Single-pair and **batch prediction** (up to 20 pairs per batch with coordinate + ground-truth CSV matching).
  - Live **Confusion Matrix**, evaluation metrics (Accuracy, Macro Precision/Recall/F1), **KDE severe-damage density**, and **Getis-Ord Gi\*** hotspot analysis.
- **Standalone Static Prototype (`index.html`)**: Self-contained browser demo presenting held-out experiment comparisons without requiring a Python backend.
- **Project Documentation & Deliverables (`output/`, `PROJECT_DETAILS_COMPLETE.md`)**: Complete technical specification, PDF reports, presentation decks, and summary figures.

---

## Repository Structure

```text
.
├── geofusion_app/                  # Flask + PyTorch full-stack web application
│   ├── server.py                   # API routes, auth, uploads, SQLite persistence
│   ├── model_runtime.py            # CLAHE, Adaptive Swin-Tiny inference, Grad-CAM
│   ├── static/                     # Frontend UI (HTML, CSS, JS, sample/benchmark visuals)
│   ├── spatial_upload_source/      # Metadata CSVs & upload instructions (batch images excluded)
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
├── CVIAN_demo_image_pairs/         # Sample street-level & satellite pairs for quick testing
├── demo_upload_images/             # Additional sample upload pairs
├── output/                         # Generated project PDFs, PPTX decks, and figures
├── build_report.py                 # Report generation script
├── index.html                      # Standalone static experiment viewer
├── PROJECT_DETAILS_COMPLETE.md     # Detailed methodology & experiment documentation
└── README.md
```

---

## Colab & Model Checkpoints (Google Drive)

Trained PyTorch checkpoints (`.pth` files exceeding GitHub's 100 MB file limit) and Colab run artifacts are hosted in Google Drive:

- **Google Drive Folder (Colab / Model Run Files & Checkpoints)**:
  https://drive.google.com/drive/folders/19L6wzz1G29aH1DseiimS2eIP0Y0d8zOj?usp=sharing

Download these three checkpoint files into `geofusion_app/instance/checkpoints/` before running live predictions:
- `street_swin_tiny_clahe.pth`
- `satellite_swin_tiny_clahe.pth`
- `swin_tiny_adaptive_reliability.pth`

---

## Quick Start (`geofusion_app`)

### Windows (PowerShell)

```powershell
cd geofusion_app

# 1. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env and set a strong GEOFUSION_SECRET_KEY

# 4. Place the 3 .pth checkpoints in instance/checkpoints/ (from the Google Drive link above)

# 5. Start the server
python -u server.py
```

Open **http://127.0.0.1:5000** in your browser, create an account, and upload a street/satellite pair (you can use samples from `CVIAN_demo_image_pairs/`).

> **Note:** PyTorch uses CUDA automatically if a compatible GPU is available; otherwise inference runs on CPU.

---

## Disclaimer

This software and its outputs are intended for academic research and demonstration. Model predictions, reliability weights, and spatial hotspot plots are exploratory outputs and are not verified structural damage assessments or emergency guidance.
