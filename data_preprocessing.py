"""
Data preprocessing module for skin disease classification.
Handles image loading, preprocessing, augmentation, and data generators.
"""

import os
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Generator, Optional
import warnings
warnings.filterwarnings('ignore')

class SkinDiseaseDataProcessor:
    """Handles data preprocessing for skin disease classification."""
    
    def __init__(self, data_dir: str = 'data', image_size: Tuple[int, int] = (224, 224)):
        """
        Initialize the data processor.
        
        Args:
            data_dir (str): Directory containing the dataset
            image_size (tuple): Target image size for preprocessing
        """
        self.data_dir = data_dir
        self.image_size = image_size
        self.label_encoder = LabelEncoder()
        self.class_names = []
        self.class_descriptions = {
            'akiec': 'Actinic keratoses and intraepithelial carcinoma',
            'bcc': 'Basal cell carcinoma',
            'bkl': 'Benign keratosis-like lesions',
            'df': 'Dermatofibroma',
            'mel': 'Melanoma',
            'nv': 'Melanocytic nevi',
            'vasc': 'Vascular lesions'
        }
        
    def load_metadata(self, metadata_file: str = 'HAM10000_metadata.csv') -> pd.DataFrame:
        """
        Load metadata from CSV file.
        
        Args:
            metadata_file (str): Path to metadata CSV file
            
        Returns:
            pd.DataFrame: Loaded metadata
        """
        metadata_path = os.path.join(self.data_dir, metadata_file)
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        metadata = pd.read_csv(metadata_path)
        print(f"Loaded metadata with {len(metadata)} samples")
        print(f"Columns: {list(metadata.columns)}")
        
        # Display class distribution
        class_counts = metadata['dx'].value_counts()
        print("\nClass Distribution:")
        for class_name, count in class_counts.items():
            description = self.class_descriptions.get(class_name, 'Unknown')
            print(f"  {class_name}: {count} samples ({description})")
        
        return metadata
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess a single image.
        
        Args:
            image_path (str): Path to the image file
            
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
        image = cv2.resize(image, self.image_size)
        
        # Normalize pixel values to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def create_data_generators(self, metadata: pd.DataFrame, test_size: float = 0.2, 
                            validation_size: float = 0.2, batch_size: int = 32) -> Tuple:
        """
        Create data generators for training, validation, and testing.
        
        Args:
            metadata (pd.DataFrame): Dataset metadata
            test_size (float): Proportion of data for testing
            validation_size (float): Proportion of training data for validation
            batch_size (int): Batch size for data generators
            
        Returns:
            tuple: (train_gen, val_gen, test_gen, class_names, steps_per_epoch)
        """
        # Encode labels
        labels = self.label_encoder.fit_transform(metadata['dx'])
        self.class_names = self.label_encoder.classes_
        
        # Split data with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            metadata['image_id'], labels, test_size=test_size, 
            random_state=42, stratify=labels
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=validation_size, 
            random_state=42, stratify=y_train
        )
        
        print(f"\nData Split:")
        print(f"  Training: {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Testing: {len(X_test)} samples")
        
        # Create data generators with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            fill_mode='nearest',
            brightness_range=[0.8, 1.2]
        )
        
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_gen = self._create_generator(
            X_train, y_train, train_datagen, batch_size, is_training=True
        )
        val_gen = self._create_generator(
            X_val, y_val, val_datagen, batch_size, is_training=False
        )
        test_gen = self._create_generator(
            X_test, y_test, val_datagen, batch_size, is_training=False
        )
        
        # Calculate steps per epoch
        steps_per_epoch = len(X_train) // batch_size
        validation_steps = len(X_val) // batch_size
        
        return train_gen, val_gen, test_gen, self.class_names, steps_per_epoch, validation_steps
    
    def _create_generator(self, image_ids: pd.Series, labels: np.ndarray, 
                         datagen: ImageDataGenerator, batch_size: int, 
                         is_training: bool) -> Generator:
        """
        Create a data generator.
        
        Args:
            image_ids (pd.Series): Image IDs
            labels (np.ndarray): Corresponding labels
            datagen (ImageDataGenerator): Data augmentation generator
            batch_size (int): Batch size
            is_training (bool): Whether this is for training
            
        Returns:
            generator: Data generator
        """
        def generator():
            while True:
                batch_images = []
                batch_labels = []
                
                # Shuffle indices for each epoch
                indices = np.arange(len(image_ids))
                np.random.shuffle(indices)
                
                for i in indices:
                    # Try both image directories
                    image_path1 = os.path.join(self.data_dir, 'images', 'HAM10000_images_part_1', f"{image_ids.iloc[i]}.jpg")
                    image_path2 = os.path.join(self.data_dir, 'images', 'HAM10000_images_part_2', f"{image_ids.iloc[i]}.jpg")
                    
                    image_path = None
                    if os.path.exists(image_path1):
                        image_path = image_path1
                    elif os.path.exists(image_path2):
                        image_path = image_path2
                    
                    if image_path is None:
                        continue
                    
                    try:
                        image = self.preprocess_image(image_path)
                        batch_images.append(image)
                        batch_labels.append(labels[i])
                        
                        if len(batch_images) == batch_size:
                            yield np.array(batch_images), tf.keras.utils.to_categorical(
                                batch_labels, num_classes=len(self.class_names)
                            )
                            batch_images = []
                            batch_labels = []
                    except Exception as e:
                        print(f"Error processing image {image_path}: {e}")
                        continue
                
                # Yield remaining samples
                if batch_images:
                    yield np.array(batch_images), tf.keras.utils.to_categorical(
                        batch_labels, num_classes=len(self.class_names)
                    )
        
        return generator()
    
    def visualize_dataset(self, metadata: pd.DataFrame, save_path: Optional[str] = None):
        """
        Visualize dataset distribution and sample images.
        
        Args:
            metadata (pd.DataFrame): Dataset metadata
            save_path (str): Path to save visualization
        """
        plt.figure(figsize=(20, 15))
        
        # Class distribution
        plt.subplot(3, 3, 1)
        class_counts = metadata['dx'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
        bars = plt.bar(class_counts.index, class_counts.values, color=colors)
        plt.title('Class Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Disease Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Age distribution
        plt.subplot(3, 3, 2)
        plt.hist(metadata['age'].dropna(), bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        plt.title('Age Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Age')
        plt.ylabel('Count')
        
        # Gender distribution
        plt.subplot(3, 3, 3)
        gender_counts = metadata['sex'].value_counts()
        plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', 
                colors=['lightcoral', 'lightblue'])
        plt.title('Gender Distribution', fontsize=14, fontweight='bold')
        
        # Localization distribution
        plt.subplot(3, 3, 4)
        loc_counts = metadata['localization'].value_counts().head(10)
        plt.bar(range(len(loc_counts)), loc_counts.values, color='lightgreen')
        plt.title('Top 10 Localizations', fontsize=14, fontweight='bold')
        plt.xlabel('Localization')
        plt.ylabel('Count')
        plt.xticks(range(len(loc_counts)), loc_counts.index, rotation=45)
        
        # Diagnosis type distribution
        plt.subplot(3, 3, 5)
        dx_type_counts = metadata['dx_type'].value_counts()
        plt.pie(dx_type_counts.values, labels=dx_type_counts.index, autopct='%1.1f%%',
                colors=['gold', 'lightcoral', 'lightblue', 'lightgreen'])
        plt.title('Diagnosis Type Distribution', fontsize=14, fontweight='bold')
        
        # Age vs Disease type
        plt.subplot(3, 3, 6)
        metadata.boxplot(column='age', by='dx', ax=plt.gca())
        plt.title('Age Distribution by Disease Type', fontsize=14, fontweight='bold')
        plt.xlabel('Disease Type')
        plt.ylabel('Age')
        plt.xticks(rotation=45)
        
        # Sample images from each class
        plt.subplot(3, 3, (7, 9))
        self._plot_sample_images(metadata)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def _plot_sample_images(self, metadata: pd.DataFrame, n_samples: int = 2):
        """Plot sample images from each class."""
        unique_classes = metadata['dx'].unique()
        n_classes = len(unique_classes)
        
        fig, axes = plt.subplots(n_classes, n_samples, figsize=(n_samples * 3, n_classes * 3))
        if n_classes == 1:
            axes = axes.reshape(1, -1)
        
        for i, class_name in enumerate(unique_classes):
            class_samples = metadata[metadata['dx'] == class_name].head(n_samples)
            
            for j in range(n_samples):
                if j < len(class_samples):
                    image_id = class_samples.iloc[j]['image_id']
                    image_path1 = os.path.join(self.data_dir, 'images', 'HAM10000_images_part_1', f"{image_id}.jpg")
                    image_path2 = os.path.join(self.data_dir, 'images', 'HAM10000_images_part_2', f"{image_id}.jpg")
                    
                    image_path = None
                    if os.path.exists(image_path1):
                        image_path = image_path1
                    elif os.path.exists(image_path2):
                        image_path = image_path2
                    
                    if image_path and os.path.exists(image_path):
                        image = cv2.imread(image_path)
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        axes[i, j].imshow(image)
                        axes[i, j].set_title(f"{class_name}", fontweight='bold')
                    else:
                        axes[i, j].text(0.5, 0.5, 'Image not found', 
                                      ha='center', va='center', transform=axes[i, j].transAxes)
                else:
                    axes[i, j].axis('off')
                
                axes[i, j].axis('off')
        
        plt.suptitle('Sample Images from Each Class', fontsize=16, fontweight='bold')
        plt.tight_layout()
    
    def get_class_info(self) -> dict:
        """
        Get information about classes.
        
        Returns:
            dict: Class information
        """
        return {
            'class_names': self.class_names.tolist(),
            'class_descriptions': self.class_descriptions,
            'num_classes': len(self.class_names)
        }

if __name__ == "__main__":
    # Example usage
    processor = SkinDiseaseDataProcessor()
    
    # Load metadata
    metadata = processor.load_metadata()
    
    # Visualize dataset
    processor.visualize_dataset(metadata, 'data_visualization.png')
    
    # Get class information
    class_info = processor.get_class_info()
    print("\nClass Information:")
    for class_name in class_info['class_names']:
        description = class_info['class_descriptions'].get(class_name, 'Unknown')
        print(f"  {class_name}: {description}")
