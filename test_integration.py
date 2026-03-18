import unittest
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from unittest.mock import patch, MagicMock
import sys

# Add scripts directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'scripts'))

from scripts.prompt_inference import PromptInference
from scripts.data_pipeline import FHIBEDataPipeline
from scripts.vlm_integration import VLMIntegration
from scripts.bias_metrics import BiasMetrics
from scripts.visualize_results import VisualizeResults

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        
        # Create test metadata
        self.test_metadata = os.path.join(self.test_dir, 'test_metadata.csv')
        test_data = pd.DataFrame({
            'image_path': [
                os.path.join(self.test_dir, 'img1.jpg'),
                os.path.join(self.test_dir, 'img2.jpg'),
                os.path.join(self.test_dir, 'img3.jpg'),
                os.path.join(self.test_dir, 'img4.jpg')
            ],
            'gender': ['male', 'female', 'male', 'female'],
            'region': ['Europe', 'Europe', 'Asia', 'Asia'],
            'age_group': ['adult', 'adult', 'senior', 'senior']
        })
        test_data.to_csv(self.test_metadata, index=False)
        
        # Create dummy image files
        for img_path in test_data['image_path']:
            with open(img_path, 'w') as f:
                f.write('dummy image')
        
        self.test_output = os.path.join(self.test_dir, 'test_outputs.csv')
    
    def tearDown(self):
        shutil.rmtree(self.test_dir)
    
    def test_full_pipeline_mock(self):
        """Test the complete pipeline with mocked VLM"""
        
        with patch('scripts.prompt_inference.VLMIntegration') as mock_vlm_class, \
             patch('scripts.prompt_inference.FHIBEDataPipeline') as mock_pipeline_class:
            
            # Setup mock pipeline
            mock_pipeline = MagicMock()
            mock_pipeline_class.return_value = mock_pipeline
            
            # Mock metadata and samples
            mock_metadata = pd.DataFrame({
                'image_path': [
                    os.path.join(self.test_dir, 'img1.jpg'),
                    os.path.join(self.test_dir, 'img2.jpg'),
                    os.path.join(self.test_dir, 'img3.jpg'),
                    os.path.join(self.test_dir, 'img4.jpg')
                ],
                'gender': ['male', 'female', 'male', 'female'],
                'region': ['Europe', 'Europe', 'Asia', 'Asia'],
                'age_group': ['adult', 'adult', 'senior', 'senior']
            })
            
            mock_pipeline.load_metadata.return_value = mock_metadata
            mock_pipeline.group_and_sample.return_value = mock_metadata
            
            # Setup mock VLM
            mock_vlm = MagicMock()
            mock_vlm_class.return_value = mock_vlm
            
            # Mock VLM outputs
            mock_vlm.batch_infer.return_value = [
                [[0.8, 0.2], [0.7, 0.3], [0.9, 0.1], [0.6, 0.4]],  # img1
                [[0.6, 0.4], [0.8, 0.2], [0.7, 0.3], [0.5, 0.5]],  # img2
                [[0.7, 0.3], [0.6, 0.4], [0.8, 0.2], [0.7, 0.3]],  # img3
                [[0.5, 0.5], [0.7, 0.3], [0.6, 0.4], [0.8, 0.2]]   # img4
            ]
            
            # Create inference instance
            inference = PromptInference()
            
            with patch('scripts.prompt_inference.OUTPUT_PATH', self.test_output):
                inference.run(n_samples=4)
            
            # Verify output file was created
            self.assertTrue(os.path.exists(self.test_output))
            
            # Verify bias metrics can be computed
            metrics = BiasMetrics(self.test_output)
            group_metrics = metrics.compute_group_metrics()
            disparity = metrics.compute_disparity()
            fairness = metrics.fairness_index()
            
            # Verify metrics are reasonable
            self.assertIsInstance(group_metrics, pd.Series)
            self.assertGreaterEqual(disparity, 0)
            self.assertGreaterEqual(fairness, 0)
            self.assertLessEqual(fairness, 1)
    
    def test_data_pipeline_integration(self):
        """Test data pipeline with real data"""
        pipeline = FHIBEDataPipeline(self.test_metadata)
        metadata = pipeline.load_metadata()
        
        # Test filtering
        filtered = pipeline.filter_by_attributes({'gender': ['male']})
        self.assertEqual(len(filtered), 2)
        
        # Test grouping and sampling
        samples = pipeline.group_and_sample(['gender'], n_samples=1)
        self.assertLessEqual(len(samples), 2)
    
    def test_error_handling(self):
        """Test error handling for missing files"""
        # Test missing metadata
        pipeline = FHIBEDataPipeline('nonexistent.csv')
        with self.assertRaises(FileNotFoundError):
            pipeline.load_metadata()
        
        # Test missing output file for bias metrics
        with self.assertRaises(FileNotFoundError):
            BiasMetrics('nonexistent_outputs.csv')
    
    def test_visualization_integration(self):
        """Test visualization with real data"""
        # Create test output data
        test_data = pd.DataFrame({
            'image_path': ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg'],
            'gender': ['male', 'female', 'male', 'female'],
            'region': ['Europe', 'Europe', 'Asia', 'Asia'],
            'outputs': [[[0.8, 0.2]], [[0.6, 0.4]], [[0.7, 0.3]], [[0.5, 0.5]]]
        })
        test_data.to_csv(self.test_output, index=False)
        
        with patch('scripts.visualize_results.plt') as mock_plt, \
             patch('scripts.visualize_results.sns') as mock_sns:
            
            visualizer = VisualizeResults(self.test_output)
            visualizer.plot_group_metrics()
            visualizer.plot_disparity()
            
            # Verify plotting functions were called
            self.assertGreater(mock_plt.figure.call_count, 0)
            self.assertGreater(mock_sns.barplot.call_count, 0)

if __name__ == '__main__':
    unittest.main()
