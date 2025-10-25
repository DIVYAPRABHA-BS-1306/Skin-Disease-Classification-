import os
import sys
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_cors import CORS
from werkzeug.utils import secure_filename
import cv2
from datetime import datetime
import json
# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from predict import SkinDiseasePredictor
from utils import validate_image_file, get_file_size_mb, clean_upload_directory, format_confidence
app = Flask(__name__)
app.secret_key = 'skin_disease_classification_secret_key_2024'
CORS(app)
# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
predictor = None
def init_predictor():
    """Initialize the predictor with the trained model."""
    global predictor
    try:
        model_path = 'models/best_efficientnet_model.h5'
        if os.path.exists(model_path):
            predictor = SkinDiseasePredictor(model_path, 
                ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'])
            print("Predictor initialized successfully")
        else:
            print(f"Model file not found: {model_path}")
            predictor = None
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        predictor = None
def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
@app.route('/')
def index():
    """Main page with upload form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction."""
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No file selected')
        return redirect(request.url)
    
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload an image file.')
        return redirect(request.url)
    
    if predictor is None:
        flash('Model not loaded. Please contact administrator.')
        return redirect(request.url)
    
    try:
        # Secure filename and save
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # Validate file
        if not validate_image_file(filepath):
            os.remove(filepath)
            flash('Invalid image file')
            return redirect(request.url)
        
        # Check file size
        file_size = get_file_size_mb(filepath)
        if file_size > MAX_FILE_SIZE / (1024 * 1024):
            os.remove(filepath)
            flash('File too large. Maximum size is 16MB.')
            return redirect(request.url)
        
        # Make prediction
        result = predictor.predict(filepath)
        
        if 'error' in result:
            os.remove(filepath)
            flash(f'Prediction error: {result["error"]}')
            return redirect(request.url)
        
        # Prepare result data
        result_data = {
            'filename': filename,
            'predicted_class': result['predicted_class'],
            'confidence': format_confidence(result['confidence']),
            'description': result['description'],
            'top3_predictions': result['top3_predictions'],
            'file_size': f"{file_size:.2f} MB"
        }
        
        # Save result to session or pass to template
        return render_template('result.html', result=result_data)
        
    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        flash(f'Error processing image: {str(e)}')
        return redirect(request.url)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction."""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        # Save file temporarily
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # Validate file
        if not validate_image_file(filepath):
            os.remove(filepath)
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Make prediction
        result = predictor.predict(filepath)
        
        # Clean up file
        os.remove(filepath)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 500
        
        # Format result
        api_result = {
            'predicted_class': result['predicted_class'],
            'confidence': result['confidence'],
            'description': result['description'],
            'top3_predictions': [
                {
                    'class': pred['class'],
                    'confidence': pred['confidence'],
                    'description': pred['description']
                }
                for pred in result['top3_predictions']
            ]
        }
        
        return jsonify(api_result)
        
    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    status = {
        'status': 'healthy',
        'model_loaded': predictor is not None,
        'timestamp': datetime.now().isoformat()
    }
    return jsonify(status)

@app.route('/about')
def about():
    """About page."""
    return render_template('about.html')

@app.route('/classes')
def classes():
    """Information about disease classes."""
    class_info = {
        'akiec': 'Actinic keratoses and intraepithelial carcinoma',
        'bcc': 'Basal cell carcinoma',
        'bkl': 'Benign keratosis-like lesions',
        'df': 'Dermatofibroma',
        'mel': 'Melanoma',
        'nv': 'Melanocytic nevi',
        'vasc': 'Vascular lesions'
    }
    return render_template('classes.html', class_info=class_info)

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    flash('File too large. Maximum size is 16MB.')
    return redirect(url_for('index'))

@app.errorhandler(404)
def not_found(e):
    """Handle 404 error."""
    return render_template('error.html', error='Page not found'), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle 500 error."""
    return render_template('error.html', error='Internal server error'), 500

@app.before_request
def before_request():
    """Clean old uploads before each request."""
    clean_upload_directory(UPLOAD_FOLDER, max_age_hours=24)

if __name__ == '__main__':
    # Initialize predictor
    init_predictor()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
