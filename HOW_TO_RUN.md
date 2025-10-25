# How to Run Backend and Frontend

This guide explains how to run the Skin Disease Classification application.

## Architecture Overview

This application uses a **Flask backend** with an integrated **HTML/CSS/JavaScript frontend**. Unlike separate frontend and backend applications, this project has:
- **Backend**: Flask server (handles API requests and serves HTML templates)
- **Frontend**: Served by Flask (HTML/CSS/JavaScript files in `templates/` and `static/`)

Since both are integrated, you only need to run one server.

---

## Prerequisites

1. **Python 3.7+** installed
2. **Required packages** installed (see Installation below)
3. **Trained model file** in the `models/` directory

---

## Quick Start (Windows)

### Option 1: Using run.bat (Recommended for Windows)

Simply double-click `run.bat` or run:
```bash
run.bat
```

This batch file will:
- Check Python installation
- Install dependencies
- Start the web application
- Open the browser to `http://localhost:5000`

### Option 2: Manual Start

1. Open PowerShell or Command Prompt in the project directory

2. Install dependencies (if not already installed):
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python app.py
```

4. Open your browser and go to: `http://localhost:5000`

---

## Installation Steps

### 1. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Ensure Model File Exists

Make sure you have a trained model file at:
```
models/best_efficientnet_model.h5
```

If you don't have the model, you'll need to train it first (see Training below).

### 4. Create Uploads Directory

The application will automatically create `static/uploads/` directory, but you can create it manually:
```bash
mkdir static\uploads
```

---

## Starting the Application

### Backend + Frontend (Together)

The Flask application serves both backend API and frontend templates:

```bash
python app.py
```

**Expected Output:**
```
Predictor initialized successfully
 * Serving Flask app 'app'
 * Debug mode: on
WARNING: This is a development server. Do not use it in a production deployment.
 * Running on http://127.0.0.1:5000
```

### Access Points

- **Web Interface**: http://localhost:5000
- **Health Check API**: http://localhost:5000/api/health
- **Predict API**: http://localhost:5000/api/predict

---

## Application Endpoints

### Frontend Pages (Web Interface)

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Main page with image upload form |
| `/about` | GET | About the application |
| `/classes` | GET | Information about disease classes |
| `/predict` | POST | Image upload and prediction |

### API Endpoints

| Endpoint | Method | Description | Response |
|----------|--------|-------------|----------|
| `/api/health` | GET | Health check | JSON status |
| `/api/predict` | POST | Image prediction | JSON prediction results |

---

## Using the Application

### 1. Web Interface

1. Open browser to `http://localhost:5000`
2. Click "Choose File" to select a skin disease image
3. Click "Analyze Image"
4. View the prediction results

### 2. API Usage

#### Health Check
```bash
curl http://localhost:5000/api/health
```

#### Image Prediction
```bash
curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/api/predict
```

Or using Python:
```python
import requests

url = "http://localhost:5000/api/predict"
files = {"file": open("image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

---

## Configuration

### Port and Host

To change the port or host, edit the last lines in `app.py`:

```python
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)  # Change port here
```

### Environment Variables

You can set environment variables for configuration:

```bash
# Windows
set FLASK_ENV=development
set SECRET_KEY=your-secret-key

# Linux/Mac
export FLASK_ENV=development
export SECRET_KEY=your-secret-key
```

---

## Troubleshooting

### Flask Compatibility Error

If you see `AttributeError: 'Flask' object has no attribute 'before_first_request'`:

This is a Flask version compatibility issue. The `before_first_request` decorator was deprecated in Flask 2.2+. The code has been fixed, but if you encounter this error:

1. Update your Flask version:
```bash
pip install flask --upgrade
```

Or for compatibility, use:
```bash
pip install flask==2.3.3
```

### Port Already in Use

If port 5000 is busy, change it in `app.py`:
```python
app.run(debug=True, port=8000)  # Use different port
```

### Model Not Found

If you see "Model file not found" error, you need to train a model:
```bash
python run.py --epochs 10
```

### Dependencies Not Installed

Reinstall dependencies:
```bash
pip install -r requirements.txt --upgrade
```

### Permission Errors (Uploads Directory)

Create the uploads directory manually:
```bash
mkdir static\uploads
```

---

## Development vs Production

### Development Mode (Current)
- Runs on Flask's built-in server
- Debug mode enabled
- Suitable for testing only

### Production Deployment

For production, use a proper WSGI server:

```bash
# Install gunicorn (already in requirements.txt)
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

Or use uWSGI:
```bash
pip install uwsgi
uwsgi --http 0.0.0.0:5000 --module app:app --processes 4
```

---

## Directory Structure

```
Skin Disease Classification from Images/
├── app.py                 # Main Flask application (backend + frontend)
├── config.py              # Configuration settings
├── models/                # Trained model files
│   └── best_efficientnet_model.h5
├── static/                # Static files (CSS, JS, uploads)
│   ├── css/
│   ├── js/
│   └── uploads/          # User uploaded images
├── templates/            # HTML templates (frontend)
│   ├── index.html
│   ├── result.html
│   ├── about.html
│   └── ...
└── src/                  # Source code
    ├── predict.py        # Prediction logic
    └── ...
```

---

## Training the Model (If Needed)

If you don't have a trained model yet:

### Quick Training (10 epochs):
```bash
python run.py --epochs 10 --batch-size 32
```

### Full Training (50 epochs):
```bash
python run.py --model-type efficientnet --epochs 50
```

This will create the model file needed for predictions.

---

## Stopping the Application

Press `Ctrl+C` in the terminal where the application is running.

---

## Summary

**To start the application:**
```bash
python app.py
```

**Access at:** `http://localhost:5000`

That's it! The Flask server runs both the backend API and serves the frontend HTML/CSS/JavaScript files together.
