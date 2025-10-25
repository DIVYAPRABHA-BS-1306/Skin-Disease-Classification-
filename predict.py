"""
Prediction module for skin disease classification.
Handles image preprocessing and model inference.
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

class SkinDiseasePredictor:
    """Handles skin disease prediction from images."""
    
    def __init__(self, model_path: str, class_names: List[str]):
        """
        Initialize the predictor.
        
        Args:
            model_path (str): Path to the trained model
            class_names (list): List of class names
        """
        self.model_path = model_path
        self.class_names = class_names
        self.model = None
        self.class_descriptions = {
            'akiec': 'Actinic keratoses and intraepithelial carcinoma',
            'bcc': 'Basal cell carcinoma',
            'bkl': 'Benign keratosis-like lesions',
            'df': 'Dermatofibroma',
            'mel': 'Melanoma',
            'nv': 'Melanocytic nevi',
            'vasc': 'Vascular lesions'
        }
        
        # Load model
        self.load_model()
    
    def load_model(self):
        """Load the trained model."""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_image(self, image_path: str, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Preprocess an image for prediction.
        
        Args:
            image_path (str): Path to the image file
            target_size (tuple): Target image size
            
        Returns:
            np.ndarray: Preprocessed image
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, target_size)
        
        # Normalize pixel values to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def preprocess_image_from_array(self, image_array: np.ndarray, 
                                  target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Preprocess an image from numpy array.
        
        Args:
            image_array (np.ndarray): Image as numpy array
            target_size (tuple): Target image size
            
        Returns:
            np.ndarray: Preprocessed image
        """
        # Convert to RGB if needed
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            # Assume it's already RGB
            image = image_array
        else:
            # Convert BGR to RGB
            image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, target_size)
        
        # Normalize pixel values to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def predict(self, image_path: str) -> Dict[str, any]:
        """
        Predict skin disease from image.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            dict: Prediction results
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_path)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get top prediction
            predicted_class_idx = np.argmax(predictions[0])
            predicted_class = self.class_names[predicted_class_idx]
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get top 3 predictions
            top3_indices = np.argsort(predictions[0])[-3:][::-1]
            top3_predictions = []
            
            for idx in top3_indices:
                top3_predictions.append({
                    'class': self.class_names[idx],
                    'confidence': float(predictions[0][idx]),
                    'description': self.class_descriptions.get(self.class_names[idx], 'Unknown')
                })
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'description': self.class_descriptions.get(predicted_class, 'Unknown'),
                'top3_predictions': top3_predictions,
                'all_predictions': {
                    class_name: float(predictions[0][i]) 
                    for i, class_name in enumerate(self.class_names)
                }
            }
            
        except Exception as e:
            return {
                'error': str(e),
                'predicted_class': None,
                'confidence': 0.0
            }
    
    def predict_from_array(self, image_array: np.ndarray) -> Dict[str, any]:
        """
        Predict skin disease from image array.
        
        Args:
            image_array (np.ndarray): Image as numpy array
            
        Returns:
            dict: Prediction results
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image_from_array(image_array)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get top prediction
            predicted_class_idx = np.argmax(predictions[0])
            predicted_class = self.class_names[predicted_class_idx]
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get top 3 predictions
            top3_indices = np.argsort(predictions[0])[-3:][::-1]
            top3_predictions = []
            
            for idx in top3_indices:
                top3_predictions.append({
                    'class': self.class_names[idx],
                    'confidence': float(predictions[0][idx]),
                    'description': self.class_descriptions.get(self.class_names[idx], 'Unknown')
                })
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'description': self.class_descriptions.get(predicted_class, 'Unknown'),
                'top3_predictions': top3_predictions,
                'all_predictions': {
                    class_name: float(predictions[0][i]) 
                    for i, class_name in enumerate(self.class_names)
                }
            }
            
        except Exception as e:
            return {
                'error': str(e),
                'predicted_class': None,
                'confidence': 0.0
            }
    
    def batch_predict(self, image_paths: List[str]) -> List[Dict[str, any]]:
        """
        Predict skin disease for multiple images.
        
        Args:
            image_paths (list): List of image paths
            
        Returns:
            list: List of prediction results
        """
        results = []
        
        for image_path in image_paths:
            result = self.predict(image_path)
            result['image_path'] = image_path
            results.append(result)
        
        return results
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get model information.
        
        Returns:
            dict: Model information
        """
        if self.model is None:
            return {'error': 'Model not loaded'}
        
        return {
            'model_path': self.model_path,
            'class_names': self.class_names,
            'num_classes': len(self.class_names),
            'input_shape': self.model.input_shape,
            'total_params': self.model.count_params()
        }

def load_predictor(model_path: str = 'models/best_efficientnet_model.h5') -> SkinDiseasePredictor:
    """
    Load a trained predictor.
    
    Args:
        model_path (str): Path to the trained model
        
    Returns:
        SkinDiseasePredictor: Loaded predictor
    """
    # Default class names for HAM10000 dataset
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    
    return SkinDiseasePredictor(model_path, class_names)

if __name__ == "__main__":
    # Example usage
    predictor = load_predictor()
    
    # Test with a sample image (if available)
    sample_image_path = "data/images/HAM10000_images_part_1/ISIC_0027419.jpg"
    
    if os.path.exists(sample_image_path):
        result = predictor.predict(sample_image_path)
        print("Prediction Result:")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Description: {result['description']}")
        
        print("\nTop 3 Predictions:")
        for i, pred in enumerate(result['top3_predictions'], 1):
            print(f"{i}. {pred['class']}: {pred['confidence']:.4f} - {pred['description']}")
    else:
        print("Sample image not found. Please provide a valid image path.")
