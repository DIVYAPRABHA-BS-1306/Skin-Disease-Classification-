# Skin Disease Classification from Images

## Project Description

Skin diseases affect millions of people globally, and early detection plays a crucial role in effective treatment. However, accurate diagnosis often requires expert dermatologists, which can be time-consuming and expensive.

This project aims to build an intelligent and automated skin disease classification system using deep learning, particularly Convolutional Neural Networks (CNNs). The system processes dermoscopic images to classify skin conditions such as eczema, melanoma, acne, and psoriasis. It enables both medical professionals and general users to detect skin issues early by uploading an image and receiving a real-time diagnostic prediction.

By training on a large dataset of labeled dermoscopic images, the model learns patterns and features unique to each condition, improving accuracy and assisting in medical decision-making.

## Features

- **Multi-class Classification**: Capable of identifying several skin conditions with a single model
- **Real-time Prediction**: Instant results after uploading a skin image
- **User Interface**: A simple frontend where users can upload photos for analysis
- **Scalable Architecture**: Can be extended to include more diseases or mobile app integration
- **Continuous Learning**: Easily updatable with new datasets to enhance performance
- **Privacy-Focused**: Ensures secure handling of personal medical images

## Technologies Used

- **Programming Language**: Python
- **Deep Learning Frameworks**:
  - TensorFlow – for building and training CNN models
  - Keras – for high-level neural network implementation
- **Image Processing**:
  - OpenCV – for pre-processing and enhancing image quality
- **Development Tools**:
  - Jupyter Notebook / Google Colab – for model development and experimentation
  - Matplotlib/Seaborn – for visualizing training progress and confusion matrices
- **Web Framework**: Flask for the web application
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap
- **Dataset**: HAM10000 (Human Against Machine with 10000 training images) – a publicly available benchmark dataset for skin lesion analysis

## Project Structure

```
Skin Disease Classification from Images/
├── README.md
├── requirements.txt
├── run.py
├── app.py
├── config.py
├── data/
│   ├── HAM10000_metadata.csv
│   └── images/
│       ├── HAM10000_images_part_1/
│       └── HAM10000_images_part_2/
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_architecture.py
│   ├── train_model.py
│   ├── predict.py
│   └── utils.py
├── models/
│   ├── best_model.h5
│   └── training_log.csv
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── uploads/
├── templates/
│   ├── index.html
│   ├── result.html
│   ├── about.html
│   ├── classes.html
│   ├── error.html
│   └── base.html
├── notebooks/
│   ├── data_exploration.ipynb
│   └── model_analysis.ipynb
└── tests/
    ├── test_data_preprocessing.py
    ├── test_model.py
    └── test_predictions.py
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd "Skin Disease Classification from Images"
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset**:
   - Download the HAM10000 dataset from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancermnist-ham10000)
   - Extract the dataset to the `data/` directory
   - Ensure the structure matches the expected format

## Usage

### Training the Model

1. **Quick Training** (for testing):
   ```bash
   python run.py --epochs 10 --batch-size 64
   ```

2. **Full Training**:
   ```bash
   python run.py --model-type efficientnet --epochs 50 --batch-size 32 --learning-rate 0.001
   ```

3. **Training with Fine-tuning**:
   ```bash
   python run.py --model-type efficientnet --epochs 30 --fine-tune
   ```

4. **Training Multiple Models**:
   ```bash
   python -c "from src.train_model import ModelTrainer; trainer = ModelTrainer(); trainer.train_multiple_models()"
   ```

### Running the Web Application

1. **Start the Flask app**:
   ```bash
   python app.py
   ```

2. **Access the web interface**:
   - Open your browser and go to `http://localhost:5000`
   - Upload a dermoscopic image for analysis

### Using the API

1. **Health Check**:
   ```bash
   curl http://localhost:5000/api/health
   ```

2. **Image Prediction**:
   ```bash
   curl -X POST -F "file=@image.jpg" http://localhost:5000/api/predict
   ```

## Model Architecture

The project uses EfficientNet-B0 as the base architecture with the following features:

- **Transfer Learning**: Pre-trained on ImageNet dataset
- **Custom Classification Head**: Dense layers with dropout for regularization
- **Data Augmentation**: Rotation, shifting, flipping, zooming
- **Optimization**: Adam optimizer with learning rate scheduling
- **Regularization**: Early stopping, dropout, batch normalization

## Supported Skin Conditions

The model can classify 7 different types of skin lesions:

1. **Actinic keratoses (akiec)**: Precancerous scaly patches
2. **Basal cell carcinoma (bcc)**: Common skin cancer
3. **Benign keratosis (bkl)**: Non-cancerous skin growths
4. **Dermatofibroma (df)**: Benign skin lesion
5. **Melanoma (mel)**: Serious skin cancer
6. **Melanocytic nevi (nv)**: Common moles
7. **Vascular lesions (vasc)**: Abnormal blood vessels

## Performance Metrics

Expected performance on the HAM10000 dataset:
- **Training Accuracy**: ~95%
- **Validation Accuracy**: ~85%
- **Test Accuracy**: ~80%

## Outcomes

- **Trained Deep Learning Model**: A well-performing CNN capable of classifying skin diseases with measurable accuracy and confidence scores
- **Prototype Application**: A working tool where users can upload dermoscopic images and get disease predictions
- **Clinical Relevance**: Demonstrates the potential of AI in healthcare diagnostics, assisting doctors in early-stage detection
- **Research Potential**: Opens up opportunities for academic research and real-world deployment in telemedicine
- **Performance Metrics**: Accuracy, precision, recall, and F1-score are calculated to validate model performance

## API Documentation

### Endpoints

- `GET /`: Main page with upload form
- `POST /predict`: Upload image and get prediction
- `GET /api/health`: Health check endpoint
- `POST /api/predict`: API endpoint for image prediction
- `GET /about`: About page
- `GET /classes`: Information about disease classes

### Response Format

```json
{
  "predicted_class": "mel",
  "confidence": 0.85,
  "description": "Melanoma",
  "top3_predictions": [
    {
      "class": "mel",
      "confidence": 0.85,
      "description": "Melanoma"
    },
    {
      "class": "nv",
      "confidence": 0.10,
      "description": "Melanocytic nevi"
    },
    {
      "class": "bkl",
      "confidence": 0.05,
      "description": "Benign keratosis-like lesions"
    }
  ]
}
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

**Important Medical Disclaimer**: This tool is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis, treatment, or advice. Always consult a qualified healthcare professional for medical concerns. The accuracy of AI predictions may vary and should not be relied upon for medical decisions.

## Acknowledgments

- HAM10000 dataset creators and contributors
- TensorFlow and Keras development teams
- OpenCV community
- Flask development team
- Bootstrap team for the frontend framework

## Contact

For questions or support, please open an issue on GitHub or contact the project maintainers.

---

**Note**: This project is for educational purposes only and should not be used for actual medical diagnosis without proper validation and regulatory approval.
