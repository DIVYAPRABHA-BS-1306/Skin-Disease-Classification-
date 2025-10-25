"""
Utility functions for the skin disease classification project.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

def create_directory_structure():
    """Create the project directory structure."""
    directories = [
        'src',
        'models',
        'static/css',
        'static/js',
        'static/uploads',
        'templates',
        'notebooks',
        'tests'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def save_config(config: Dict[str, Any], filepath: str):
    """
    Save configuration to JSON file.
    
    Args:
        config (dict): Configuration dictionary
        filepath (str): Path to save the config
    """
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"Configuration saved to {filepath}")

def load_config(filepath: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        filepath (str): Path to the config file
        
    Returns:
        dict: Configuration dictionary
    """
    with open(filepath, 'r') as f:
        config = json.load(f)
    print(f"Configuration loaded from {filepath}")
    return config

def save_predictions(predictions: List[Dict[str, Any]], filepath: str):
    """
    Save predictions to JSON file.
    
    Args:
        predictions (list): List of prediction dictionaries
        filepath (str): Path to save the predictions
    """
    with open(filepath, 'w') as f:
        json.dump(predictions, f, indent=4)
    print(f"Predictions saved to {filepath}")

def load_predictions(filepath: str) -> List[Dict[str, Any]]:
    """
    Load predictions from JSON file.
    
    Args:
        filepath (str): Path to the predictions file
        
    Returns:
        list: List of prediction dictionaries
    """
    with open(filepath, 'r') as f:
        predictions = json.load(f)
    print(f"Predictions loaded from {filepath}")
    return predictions

def plot_class_distribution(metadata: pd.DataFrame, save_path: Optional[str] = None):
    """
    Plot class distribution from metadata.
    
    Args:
        metadata (pd.DataFrame): Dataset metadata
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(12, 6))
    
    # Class distribution
    class_counts = metadata['dx'].value_counts()
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
    
    bars = plt.bar(class_counts.index, class_counts.values, color=colors)
    plt.title('Class Distribution in Dataset', fontsize=16, fontweight='bold')
    plt.xlabel('Disease Type', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to {save_path}")
    
    plt.show()

def plot_training_metrics(history, save_path: Optional[str] = None):
    """
    Plot training metrics.
    
    Args:
        history: Training history object
        save_path (str): Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0, 0].set_title('Model Accuracy', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot loss
    axes[0, 1].plot(history.history['loss'], label='Training Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
    axes[0, 1].set_title('Model Loss', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot learning rate if available
    if 'lr' in history.history:
        axes[1, 0].plot(history.history['lr'])
        axes[1, 0].set_title('Learning Rate', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot accuracy difference
    acc_diff = np.array(history.history['val_accuracy']) - np.array(history.history['accuracy'])
    axes[1, 1].plot(acc_diff, color='red', alpha=0.7)
    axes[1, 1].set_title('Overfitting Indicator (Val Acc - Train Acc)', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy Difference')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training metrics plot saved to {save_path}")
    
    plt.show()

def calculate_model_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                          class_names: List[str]) -> Dict[str, Any]:
    """
    Calculate comprehensive model metrics.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): List of class names
        
    Returns:
        dict: Model metrics
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from sklearn.metrics import classification_report, confusion_matrix
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'classification_report': report,
        'confusion_matrix': cm.tolist()
    }

def save_model_metrics(metrics: Dict[str, Any], filepath: str):
    """
    Save model metrics to JSON file.
    
    Args:
        metrics (dict): Model metrics dictionary
        filepath (str): Path to save the metrics
    """
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Model metrics saved to {filepath}")

def load_model_metrics(filepath: str) -> Dict[str, Any]:
    """
    Load model metrics from JSON file.
    
    Args:
        filepath (str): Path to the metrics file
        
    Returns:
        dict: Model metrics dictionary
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    print(f"Model metrics loaded from {filepath}")
    return metrics

def validate_image_file(filepath: str) -> bool:
    """
    Validate if the file is a valid image.
    
    Args:
        filepath (str): Path to the image file
        
    Returns:
        bool: True if valid image, False otherwise
    """
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    if not os.path.exists(filepath):
        return False
    
    _, ext = os.path.splitext(filepath.lower())
    return ext in valid_extensions

def get_file_size_mb(filepath: str) -> float:
    """
    Get file size in MB.
    
    Args:
        filepath (str): Path to the file
        
    Returns:
        float: File size in MB
    """
    if not os.path.exists(filepath):
        return 0.0
    
    size_bytes = os.path.getsize(filepath)
    return size_bytes / (1024 * 1024)

def clean_upload_directory(upload_dir: str = 'static/uploads', max_age_hours: int = 24):
    """
    Clean old files from upload directory.
    
    Args:
        upload_dir (str): Upload directory path
        max_age_hours (int): Maximum age of files in hours
    """
    import time
    
    if not os.path.exists(upload_dir):
        return
    
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    
    for filename in os.listdir(upload_dir):
        filepath = os.path.join(upload_dir, filename)
        if os.path.isfile(filepath):
            file_age = current_time - os.path.getctime(filepath)
            if file_age > max_age_seconds:
                os.remove(filepath)
                print(f"Removed old file: {filename}")

def format_confidence(confidence: float) -> str:
    """
    Format confidence score as percentage.
    
    Args:
        confidence (float): Confidence score (0-1)
        
    Returns:
        str: Formatted confidence percentage
    """
    return f"{confidence * 100:.2f}%"

def get_class_color(class_name: str) -> str:
    """
    Get color for class visualization.
    
    Args:
        class_name (str): Class name
        
    Returns:
        str: Hex color code
    """
    colors = {
        'akiec': '#FF6B6B',
        'bcc': '#4ECDC4',
        'bkl': '#45B7D1',
        'df': '#96CEB4',
        'mel': '#FFEAA7',
        'nv': '#DDA0DD',
        'vasc': '#98D8C8'
    }
    return colors.get(class_name, '#95A5A6')

def create_summary_report(results: Dict[str, Any], save_path: str):
    """
    Create a summary report of training results.
    
    Args:
        results (dict): Training results
        save_path (str): Path to save the report
    """
    report = f"""
# Skin Disease Classification Training Report

## Model Information
- Model Type: {results.get('model_type', 'N/A')}
- Epochs: {results.get('epochs', 'N/A')}
- Batch Size: {results.get('batch_size', 'N/A')}
- Learning Rate: {results.get('learning_rate', 'N/A')}

## Performance Metrics
- Final Validation Accuracy: {results.get('final_accuracy', 0):.4f}
- Final Validation Loss: {results.get('final_loss', 0):.4f}
- Test Accuracy: {results.get('test_accuracy', 0):.4f}
- Test Loss: {results.get('test_loss', 0):.4f}

## Classes
{', '.join(results.get('class_names', []))}

## Training Configuration
- Optimizer: {results.get('optimizer', 'N/A')}
- Fine-tuning: {results.get('fine_tune', False)}

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open(save_path, 'w') as f:
        f.write(report)
    
    print(f"Summary report saved to {save_path}")

if __name__ == "__main__":
    # Example usage
    print("Utility functions for skin disease classification project")
    
    # Create directory structure
    create_directory_structure()
    
    # Example configuration
    config = {
        'model_type': 'efficientnet',
        'epochs': 50,
        'batch_size': 32,
        'learning_rate': 0.001,
        'optimizer': 'adam'
    }
    
    # Save configuration
    save_config(config, 'config.json')
    
    # Load configuration
    loaded_config = load_config('config.json')
    print(f"Loaded config: {loaded_config}")
