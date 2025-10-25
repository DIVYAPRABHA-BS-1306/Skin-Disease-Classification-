"""
Test files for the skin disease classification project.
"""

import unittest
import numpy as np
import pandas as pd
import os
import sys
import tempfile
import shutil

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from data_preprocessing import SkinDiseaseDataProcessor
from model_architecture import SkinDiseaseClassifier
from predict import SkinDiseasePredictor
from utils import validate_image_file, format_confidence, get_class_color

class TestDataPreprocessing(unittest.TestCase):
    """Test cases for data preprocessing module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = SkinDiseaseDataProcessor()
        
    def test_processor_initialization(self):
        """Test processor initialization."""
        self.assertEqual(self.processor.data_dir, 'data')
        self.assertEqual(self.processor.image_size, (224, 224))
        self.assertIsNotNone(self.processor.label_encoder)
        
    def test_class_descriptions(self):
        """Test class descriptions."""
        descriptions = self.processor.class_descriptions
        self.assertIn('mel', descriptions)
        self.assertIn('nv', descriptions)
        self.assertIn('bcc', descriptions)
        
    def test_preprocess_image(self):
        """Test image preprocessing."""
        # Create a dummy image
        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Save dummy image temporarily
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            import cv2
            cv2.imwrite(tmp_file.name, dummy_image)
            
            try:
                processed = self.processor.preprocess_image(tmp_file.name)
                self.assertEqual(processed.shape, (224, 224, 3))
                self.assertTrue(np.all(processed >= 0) and np.all(processed <= 1))
            finally:
                os.unlink(tmp_file.name)

class TestModelArchitecture(unittest.TestCase):
    """Test cases for model architecture module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.classifier = SkinDiseaseClassifier()
        
    def test_classifier_initialization(self):
        """Test classifier initialization."""
        self.assertEqual(self.classifier.input_shape, (224, 224, 3))
        self.assertEqual(self.classifier.num_classes, 7)
        self.assertEqual(self.classifier.model_type, 'efficientnet')
        
    def test_build_model(self):
        """Test model building."""
        model = self.classifier.build_model()
        self.assertIsNotNone(model)
        self.assertEqual(model.input_shape[1:], (224, 224, 3))
        self.assertEqual(model.output_shape[1], 7)
        
    def test_compile_model(self):
        """Test model compilation."""
        self.classifier.build_model()
        self.classifier.compile_model()
        self.assertIsNotNone(self.classifier.model.optimizer)
        self.assertIsNotNone(self.classifier.model.loss)
        
    def test_get_model_info(self):
        """Test getting model information."""
        self.classifier.build_model()
        info = self.classifier.get_model_info()
        self.assertIn('model_type', info)
        self.assertIn('input_shape', info)
        self.assertIn('num_classes', info)
        self.assertIn('total_params', info)

class TestPrediction(unittest.TestCase):
    """Test cases for prediction module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
        
    def test_predictor_initialization(self):
        """Test predictor initialization."""
        # This will fail if model doesn't exist, which is expected in tests
        with self.assertRaises(Exception):
            SkinDiseasePredictor('nonexistent_model.h5', self.class_names)
    
    def test_preprocess_image_from_array(self):
        """Test image preprocessing from array."""
        # Create a dummy predictor without loading model
        predictor = SkinDiseasePredictor.__new__(SkinDiseasePredictor)
        predictor.class_names = self.class_names
        
        # Create dummy image array
        dummy_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        processed = predictor.preprocess_image_from_array(dummy_image)
        
        self.assertEqual(processed.shape, (1, 224, 224, 3))
        self.assertTrue(np.all(processed >= 0) and np.all(processed <= 1))

class TestUtils(unittest.TestCase):
    """Test cases for utility functions."""
    
    def test_validate_image_file(self):
        """Test image file validation."""
        # Test with non-existent file
        self.assertFalse(validate_image_file('nonexistent.jpg'))
        
        # Test with valid extension
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            tmp_file.write(b'dummy content')
            tmp_file.flush()
            
            try:
                self.assertTrue(validate_image_file(tmp_file.name))
            finally:
                os.unlink(tmp_file.name)
    
    def test_format_confidence(self):
        """Test confidence formatting."""
        self.assertEqual(format_confidence(0.85), "85.00%")
        self.assertEqual(format_confidence(0.1234), "12.34%")
        self.assertEqual(format_confidence(1.0), "100.00%")
    
    def test_get_class_color(self):
        """Test class color retrieval."""
        self.assertEqual(get_class_color('mel'), '#FFEAA7')
        self.assertEqual(get_class_color('nv'), '#DDA0DD')
        self.assertEqual(get_class_color('unknown'), '#95A5A6')

class TestIntegration(unittest.TestCase):
    """Integration tests."""
    
    def test_data_processor_with_metadata(self):
        """Test data processor with actual metadata."""
        if os.path.exists('data/HAM10000_metadata.csv'):
            processor = SkinDiseaseDataProcessor()
            metadata = processor.load_metadata()
            
            self.assertIsInstance(metadata, pd.DataFrame)
            self.assertGreater(len(metadata), 0)
            self.assertIn('dx', metadata.columns)
            self.assertIn('image_id', metadata.columns)
        else:
            self.skipTest("Metadata file not found")

if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestDataPreprocessing))
    test_suite.addTest(unittest.makeSuite(TestModelArchitecture))
    test_suite.addTest(unittest.makeSuite(TestPrediction))
    test_suite.addTest(unittest.makeSuite(TestUtils))
    test_suite.addTest(unittest.makeSuite(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\nTests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  {test}: {traceback}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  {test}: {traceback}")
