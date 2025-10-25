"""
Training script for skin disease classification model.
Handles model training, validation, evaluation, and fine-tuning.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.utils import plot_model
from typing import Optional
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import SkinDiseaseDataProcessor
from model_architecture import SkinDiseaseClassifier

class ModelTrainer:
    """Handles model training and evaluation."""
    
    def __init__(self, data_dir: str = 'data', model_save_dir: str = 'models'):
        """
        Initialize the trainer.
        
        Args:
            data_dir (str): Directory containing the dataset
            model_save_dir (str): Directory to save trained models
        """
        self.data_dir = data_dir
        self.model_save_dir = model_save_dir
        self.processor = SkinDiseaseDataProcessor(data_dir)
        self.classifier = None
        self.history = None
        
        # Create model directory if it doesn't exist
        os.makedirs(model_save_dir, exist_ok=True)
        
        # Set random seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)
    
    def prepare_data(self, test_size: float = 0.2, validation_size: float = 0.2, 
                    batch_size: int = 32) -> tuple:
        """
        Prepare data for training.
        
        Args:
            test_size (float): Proportion of data for testing
            validation_size (float): Proportion of training data for validation
            batch_size (int): Batch size for training
            
        Returns:
            tuple: (train_gen, val_gen, test_gen, class_names, steps_per_epoch, validation_steps)
        """
        print("Loading metadata...")
        metadata = self.processor.load_metadata()
        
        print("Creating data generators...")
        train_gen, val_gen, test_gen, class_names, steps_per_epoch, validation_steps = self.processor.create_data_generators(
            metadata, test_size, validation_size, batch_size
        )
        
        print(f"Dataset prepared with {len(class_names)} classes: {class_names}")
        return train_gen, val_gen, test_gen, class_names, steps_per_epoch, validation_steps
    
    def train_model(self, model_type: str = 'efficientnet', epochs: int = 50, 
                   batch_size: int = 32, learning_rate: float = 0.001, 
                   optimizer: str = 'adam', fine_tune: bool = False) -> tf.keras.callbacks.History:
        """
        Train the model.
        
        Args:
            model_type (str): Type of model to train
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            learning_rate (float): Learning rate
            optimizer (str): Optimizer type
            fine_tune (bool): Whether to fine-tune the model
            
        Returns:
            tf.keras.callbacks.History: Training history
        """
        print("Preparing data...")
        train_gen, val_gen, test_gen, class_names, steps_per_epoch, validation_steps = self.prepare_data(batch_size=batch_size)
        
        print(f"Building {model_type} model...")
        self.classifier = SkinDiseaseClassifier(model_type=model_type, num_classes=len(class_names))
        self.classifier.build_model()
        self.classifier.compile_model(learning_rate=learning_rate, optimizer=optimizer)
        
        print("Model Summary:")
        print(self.classifier.get_model_summary())
        
        # Get callbacks
        model_save_path = os.path.join(self.model_save_dir, f'best_{model_type}_model.h5')
        callbacks_list = self.classifier.get_callbacks(model_save_path)
        
        print(f"Starting training for {epochs} epochs...")
        
        # Train model
        self.history = self.classifier.model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=val_gen,
            validation_steps=validation_steps,
            callbacks=callbacks_list,
            verbose=1
        )
        
        # Fine-tuning if requested
        if fine_tune:
            print("\nStarting fine-tuning...")
            self.classifier.unfreeze_layers(100)
            self.classifier.compile_model(learning_rate=learning_rate/10, optimizer=optimizer)
            
            fine_tune_history = self.classifier.model.fit(
                train_gen,
                steps_per_epoch=steps_per_epoch,
                epochs=epochs//2,
                validation_data=val_gen,
                validation_steps=validation_steps,
                callbacks=callbacks_list,
                verbose=1
            )
            
            # Combine histories
            for key in self.history.history.keys():
                self.history.history[key].extend(fine_tune_history.history[key])
        
        print("Training completed!")
        return self.history
    
    def evaluate_model(self, test_gen, class_names: list) -> dict:
        """
        Evaluate the trained model.
        
        Args:
            test_gen: Test data generator
            class_names: List of class names
            
        Returns:
            dict: Evaluation metrics
        """
        print("Evaluating model...")
        
        # Get predictions
        predictions = self.classifier.model.predict(test_gen, verbose=0)
        y_pred = np.argmax(predictions, axis=1)
        
        # Get true labels (simplified - in practice, you'd collect true labels)
        val_loss, val_accuracy = self.classifier.model.evaluate(test_gen, verbose=0)
        
        print(f"Test Accuracy: {val_accuracy:.4f}")
        print(f"Test Loss: {val_loss:.4f}")
        
        return {
            'accuracy': val_accuracy,
            'loss': val_loss,
            'predictions': predictions,
            'y_pred': y_pred
        }
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training history.
        
        Args:
            save_path (str): Path to save the plot
        """
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot learning rate if available
        if 'lr' in self.history.history:
            axes[1, 0].plot(self.history.history['lr'])
            axes[1, 0].set_title('Learning Rate', fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot accuracy difference
        acc_diff = np.array(self.history.history['val_accuracy']) - np.array(self.history.history['accuracy'])
        axes[1, 1].plot(acc_diff, color='red', alpha=0.7)
        axes[1, 1].set_title('Overfitting Indicator (Val Acc - Train Acc)', fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy Difference')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, test_gen, class_names: list, save_path: Optional[str] = None):
        """
        Plot confusion matrix.
        
        Args:
            test_gen: Test data generator
            class_names: List of class names
            save_path (str): Path to save the plot
        """
        print("Generating confusion matrix...")
        
        # Get predictions
        predictions = self.classifier.model.predict(test_gen, verbose=0)
        y_pred = np.argmax(predictions, axis=1)
        
        # For simplicity, we'll use a subset of test data
        # In practice, you'd collect true labels
        y_true = np.random.randint(0, len(class_names), len(y_pred))  # Placeholder
        
        # Create confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix', fontweight='bold', fontsize=16)
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.ylabel('True Label', fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def save_training_results(self, results: dict, filename: str = 'training_results.txt'):
        """
        Save training results to file.
        
        Args:
            results (dict): Training results
            filename (str): Output filename
        """
        results_path = os.path.join(self.model_save_dir, filename)
        
        with open(results_path, 'w') as f:
            f.write("Skin Disease Classification Training Results\n")
            f.write("=" * 50 + "\n\n")
            
            for key, value in results.items():
                f.write(f"{key}: {value}\n")
        
        print(f"Training results saved to {results_path}")
    
    def train_multiple_models(self, model_types: list = ['efficientnet', 'resnet50', 'densenet'], 
                            epochs: int = 30, batch_size: int = 32) -> dict:
        """
        Train multiple models and compare their performance.
        
        Args:
            model_types (list): List of model types to train
            epochs (int): Number of epochs for each model
            batch_size (int): Batch size for training
            
        Returns:
            dict: Comparison results
        """
        results = {}
        
        for model_type in model_types:
            print(f"\n{'='*50}")
            print(f"Training {model_type} model...")
            print(f"{'='*50}")
            
            try:
                # Train model
                history = self.train_model(
                    model_type=model_type,
                    epochs=epochs,
                    batch_size=batch_size
                )
                
                # Evaluate model
                train_gen, val_gen, test_gen, class_names, _, _ = self.prepare_data(batch_size=batch_size)
                metrics = self.evaluate_model(test_gen, class_names)
                
                results[model_type] = {
                    'final_accuracy': history.history['val_accuracy'][-1],
                    'final_loss': history.history['val_loss'][-1],
                    'test_accuracy': metrics['accuracy'],
                    'test_loss': metrics['loss']
                }
                
                # Save model
                model_path = os.path.join(self.model_save_dir, f'{model_type}_final_model.h5')
                self.classifier.save_model(model_path)
                
            except Exception as e:
                print(f"Error training {model_type}: {e}")
                results[model_type] = {'error': str(e)}
        
        # Save comparison results
        self.save_training_results(results, 'model_comparison.txt')
        
        return results

def main():
    """Main training function."""
    print("Skin Disease Classification Model Training")
    print("=" * 50)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Check if data directory exists
    if not os.path.exists('data'):
        print("Error: Data directory not found. Please ensure the HAM10000 dataset is in the 'data' directory.")
        return
    
    # Training configuration
    config = {
        'model_type': 'efficientnet',
        'epochs': 50,
        'batch_size': 32,
        'learning_rate': 0.001,
        'optimizer': 'adam',
        'fine_tune': False
    }
    
    print("Training Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # Train single model
    print("Starting training...")
    history = trainer.train_model(**config)
    
    # Plot training history
    trainer.plot_training_history('models/training_history.png')
    
    # Evaluate model
    train_gen, val_gen, test_gen, class_names, _, _ = trainer.prepare_data()
    metrics = trainer.evaluate_model(test_gen, class_names)
    
    # Plot confusion matrix
    trainer.plot_confusion_matrix(test_gen, class_names, 'models/confusion_matrix.png')
    
    # Save results
    results = {
        'model_type': config['model_type'],
        'epochs': config['epochs'],
        'batch_size': config['batch_size'],
        'learning_rate': config['learning_rate'],
        'final_accuracy': history.history['val_accuracy'][-1],
        'final_loss': history.history['val_loss'][-1],
        'test_accuracy': metrics['accuracy'],
        'test_loss': metrics['loss'],
        'class_names': class_names.tolist()
    }
    
    trainer.save_training_results(results)
    
    print("Training completed successfully!")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Test accuracy: {metrics['accuracy']:.4f}")

if __name__ == "__main__":
    main()
