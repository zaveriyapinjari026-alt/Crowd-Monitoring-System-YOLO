# Crowd Monitoring System using YOLO

A Flask web application that counts people in **images, uploaded videos and a live webcam feed** using a pre-trained **YOLO (Ultralytics)** person detector and OpenCV. It raises an alert when the number of people crosses a threshold set by the user.

## Features
- Image, video and live webcam people counting (COCO `person` class only)
- Custom crowd threshold with risk levels: LOW / MODERATE / HIGH / CRITICAL
- Audible and visual alerts in live monitoring
- User registration and login
- SQLite history with filters, dashboard statistics and CSV export
- PDF analysis reports

## Tech Stack
Python, Flask, OpenCV, Ultralytics YOLO (yolo11n.pt), SQLite, ReportLab, HTML, CSS, JavaScript

## Run Locally
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py

Open http://127.0.0.1:5000. The YOLO model downloads automatically on first run. No GPU or paid API is needed.

## Note
Detection accuracy depends on lighting, camera angle and crowd density.
