# Brain Tumor Detection and Screening using AI

A web application that detects and classifies brain tumors in MRI scans using deep learning. It classifies images into four categories — **glioma**, **meningioma**, **no tumor**, and **pituitary** — and shows a Grad-CAM heatmap of the region the model focused on.

> This project is for educational purposes only and is not a medical device.

## Features

- 4-class MRI classification (glioma, meningioma, no tumor, pituitary)
- Grad-CAM heatmap overlay showing the detected region
- Confidence score for every prediction
- User accounts (register / login)
- Per-user prediction history
- Model auto-downloads on first run

## Screenshots

| Result with Grad-CAM | History |
| --- | --- |
| ![Result](screenshots/result.png) | ![History](screenshots/history.png) |

## Model

- ResNet50 with ImageNet weights, fine-tuned with a custom classification head
- Input: 224 × 224 RGB images
- Trained on the [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) with data augmentation
- Test accuracy: **97.03%**
- Training notebook and plots are in [`training/`](training/)

## Tech stack

- Python, Flask, Flask-Login, Flask-SQLAlchemy
- TensorFlow / Keras
- SQLite
- HTML, CSS (Jinja2 templates)

## Running locally

```bash
git clone https://github.com/Shubhampm18/brain-tumor-detection-ai.git
cd brain-tumor-detection-ai

python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

python run.py
```

Open http://localhost:5000, register an account, and upload an MRI image.

The model file (169 MB) is not stored in the repo — it is downloaded automatically from Google Drive on first run.

## Running with Docker

```bash
docker build -t brain-tumor-detection .
docker run -p 5000:5000 brain-tumor-detection
```

## Project structure

```
app/
├── __init__.py      # app factory, database setup
├── routes.py        # pages: home, dashboard, upload, result, history
├── auth.py          # register, login, logout
├── models.py        # User and Prediction database models
├── predict.py       # model loading and prediction
├── gradcam.py       # Grad-CAM heatmap generation
├── templates/       # HTML pages
└── static/          # CSS and images
training/            # training notebook and plots
config.py            # configuration
run.py               # entry point
```
