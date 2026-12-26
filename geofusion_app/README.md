# GeoFusion account and prediction app

This is a local full-stack web app based on the adaptive Swin-Tiny experiment in `Swin-Tiny.ipynb`.

## Features

- Register, sign in, and log out with server-side validation and password hashing.
- Store account records and each user's prediction history in a local SQLite database.
- Upload a street image and matching satellite image; the server checks their formats and size.
- Apply the notebook's CLAHE preprocessing automatically to both images, then run the trained adaptive Swin-Tiny model.
- Show class scores, learned street/satellite reliability weights, enhanced images, and an optional coordinate plot.
- Keep uploaded images and history separated by account.

## Setup on Windows

1. Download these three files from the [Google Drive model folder](https://drive.google.com/drive/folders/19L6wzz1G29aH1DseiimS2eIP0Y0d8zOj?usp=sharing) (`MyDrive/GeoFusion_DamageNet/SwinTiny`) and copy them into `instance/checkpoints/`:
   - `street_swin_tiny_clahe.pth`
   - `satellite_swin_tiny_clahe.pth`
   - `swin_tiny_adaptive_reliability.pth`
2. Copy `.env.example` to `.env` and replace `GEOFUSION_SECRET_KEY` with a long random value. Open PowerShell in this `geofusion_app` folder and run:

```powershell
# Create and activate an isolated Python environment.
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install the web server, image processing, and model libraries.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Start the app on this computer.
python server.py
```

3. Open `http://127.0.0.1:5000` in your browser, create an account, and upload a paired image set.

The app uses CUDA when PyTorch detects a compatible GPU; otherwise it runs on CPU. First prediction may take longer while Swin-Tiny loads into memory.

## Checkpoint compatibility

The loader rebuilds the Swin-Tiny classifier and adaptive fusion layers from the notebook architecture. If it reports a checkpoint mismatch, use the three `.pth` files saved by the same `Swin-Tiny.ipynb` run. The app does not substitute a different model.

## What the map means

The history map plots the coordinates entered with each prediction and colors each point by predicted class. It is a simple spatial plot without basemap tiles. The prediction itself does not validate the location or damage in the real world.

## Local-demo security

The default server binds to `127.0.0.1`, so it is accessible only from this computer. Passwords are stored as scrypt hashes, sessions use HTTP-only SameSite cookies, API writes check a CSRF token, and image routes require the owning account. The local app is intended for a classroom demo; do not expose it to the internet without production deployment, HTTPS, a managed secret key, rate limiting, and a security review.
