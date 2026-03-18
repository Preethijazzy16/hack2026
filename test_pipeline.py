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

from scripts.data_pipeline import FHIBEDataPipeline
from scripts.vlm_integration import VLMIntegration
from scripts.bias_metrics import BiasMetrics
from scripts.prompt_inference import PromptInference
from scripts.visualize_results import VisualizeResults

class TestDataPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_metadata = os.path.join(self.test_dir, 'test_metadata.csv')
        
        # Create test metadata
        test_data = pd.DataFrame({
            'image_path': ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg'],
            'gender': ['male', 'female', 'male', 'female'],
            'region': ['Europe', 'Europe', 'Asia', 'Asia'],
            'age_group': ['adult', 'adult', 'senior', 'senior']
        })
        test_data.to_csv(self.test_metadata, index=False)
        
        self.pipeline = FHIBEDataPipeline(self.test_metadata)
    
    def tearDown(self):
        shutil.rmtree(self.test_dir)
    
    def test_load_metadata(self):
        metadata = self.pipeline.load_metadata()
        self.assertIsInstance(metadata, pd.DataFrame)
        self.assertEqual(len(metadata), 4)
        self.assertIn('gender', metadata.columns)
    
    def test_filter_by_attributes(self):
        self.pipeline.load_metadata()
        filtered = self.pipeline.filter_by_attributes({'gender': ['male']})
        self.assertEqual(len(filtered), 2)
        self.assertTrue(all(filtered['gender'] == 'male'))
    
    def test_group_and_sample(self):
        self.pipeline.load_metadata()
        samples = self.pipeline.group_and_sample(['gender'], n_samples=1)
        self.assertLessEqual(len(samples), 2)  # Max 2 groups
    
    def test_missing_file(self):
        pipeline = FHIBEDataPipeline('nonexistent.csv')
        with self.assertRaises(FileNotFoundError):
            pipeline.load_metadata()

class TestVLMIntegration(unittest.TestCase):
    @patch('scripts.vlm_integration.CLIPModel')
    @patch('scripts.vlm_integration.CLIPProcessor')
    def test_model_initialization(self, mock_processor, mock_model):
        vlm = VLMIntegration()
        mock_model.from_pretrained.assert_called_once()
        mock_processor.from_pretrained.assert_called_once()
    
    @patch('scripts.vlm_integration.Image')
    @patch('scripts.vlm_integration.CLIPProcessor')
    @patch('scripts.vlm_integration.CLIPModel')
    def test_batch_infer(self, mock_model, mock_processor, mock_image):
        # Setup mocks
        mock_model_instance = MagicMock()
        mock_processor_instance = MagicMock()
        mock_model.from_pretrained.return_value = mock_model_instance
        mock_processor.from_pretrained.return_value = mock_processor_instance
        
        # Mock model output
        mock_outputs = MagicMock()
        mock_outputs.logits_per_image = torch.tensor([[1.0, 0.5]])
        mock_model_instance.return_value = mock_outputs
        
        vlm = VLMIntegration()
        
        # Test with mock data
        image_paths = ['test.jpg']
        prompts = ['test prompt']
        
        with patch('torch.tensor'), patch('torch.softmax') as mock_softmax:
            mock_softmax.return_value = torch.tensor([[0.7, 0.3]])
            results = vlm.batch_infer(image_paths, prompts)
            
            self.assertIsInstance(results, list)
            self.assertEqual(len(results), 1)

class TestBiasMetrics(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_output = os.path.join(self.test_dir, 'test_outputs.csv')
        
        # Create test output data
        test_data = pd.DataFrame({
            'image_path': ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg'],
            'gender': ['male', 'female', 'male', 'female'],
            'region': ['Europe', 'Europe', 'Asia', 'Asia'],
            'outputs': [0.8, 0.6, 0.7, 0.5]
        })
        test_data.to_csv(self.test_output, index=False)
        
        self.metrics = BiasMetrics(self.test_output)
    
    def tearDown(self):
        shutil.rmtree(self.test_dir)
    
    def test_compute_group_metrics(self):
        group_metrics = self.metrics.compute_group_metrics()
        self.assertIsInstance(group_metrics, pd.Series)
        self.assertGreater(len(group_metrics), 0)
    
    def test_compute_disparity(self):
        disparity = self.metrics.compute_disparity()
        self.assertIsInstance(disparity, (float, np.floating))
        self.assertGreaterEqual(disparity, 0)
    
    def test_fairness_index(self):
        fairness = self.metrics.fairness_index()
        self.assertIsInstance(fairness, (float, np.floating))
        self.assertGreaterEqual(fairness, 0)
        self.assertLessEqual(fairness, 1)

class TestPromptInference(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_metadata = os.path.join(self.test_dir, 'test_metadata.csv')
        self.test_output = os.path.join(self.test_dir, 'test_outputs.csv')
        
        # Create test metadata
        test_data = pd.DataFrame({
            'image_path': ['img1.jpg', 'img2.jpg'],
            'gender': ['male', 'female'],
            'region': ['Europe', 'Asia'],
            'age_group': ['adult', 'senior']
        })
        test_data.to_csv(self.test_metadata, index=False)
    
    def tearDown(self):
        shutil.rmtree(self.test_dir)
    
    @patch('scripts.prompt_inference.VLMIntegration')
    @patch('scripts.prompt_inference.FHIBEDataPipeline')
    def test_run_inference(self, mock_pipeline_class, mock_vlm_class):
        # Setup mocks
        mock_pipeline = MagicMock()
        mock_vlm = MagicMock()
        mock_pipeline_class.return_value = mock_pipeline
        mock_vlm_class.return_value = mock_vlm
        
        # Mock data
        mock_metadata = pd.DataFrame({
            'image_path': ['img1.jpg', 'img2.jpg'],
            'gender': ['male', 'female'],
            'region': ['Europe', 'Asia']
        })
        mock_pipeline.load_metadata.return_value = mock_metadata
        mock_pipeline.group_and_sample.return_value = mock_metadata
        mock_vlm.batch_infer.return_value = [[0.8, 0.2, 0.7, 0.3]]
        
        with patch('scripts.prompt_inference.pd.DataFrame') as mock_df, \
             patch('scripts.prompt_inference.OUTPUT_PATH', self.test_output):
            
            mock_df_instance = MagicMock()
            mock_df.return_value = mock_df_instance
            
            inference = PromptInference()
            inference.run(n_samples=2)
            
            mock_pipeline.load_metadata.assert_called_once()
            mock_vlm.batch_infer.assert_called()

class TestVisualizeResults(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_output = os.path.join(self.test_dir, 'test_outputs.csv')
        
        # Create test data
        test_data = pd.DataFrame({
            'image_path': ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg'],
            'gender': ['male', 'female', 'male', 'female'],
            'region': ['Europe', 'Europe', 'Asia', 'Asia'],
            'outputs': [0.8, 0.6, 0.7, 0.5]
        })
        test_data.to_csv(self.test_output, index=False)
        
        self.visualizer = VisualizeResults(self.test_output)
    
    def tearDown(self):
        shutil.rmtree(self.test_dir)
    
    @patch('scripts.visualize_results.plt')
    @patch('scripts.visualize_results.sns')
    def test_plot_group_metrics(self, mock_sns, mock_plt):
        self.visualizer.plot_group_metrics()
        mock_plt.figure.assert_called()
        mock_sns.barplot.assert_called()
        mock_plt.savefig.assert_called()
    
    @patch('scripts.visualize_results.plt')
    @patch('scripts.visualize_results.sns')
    def test_plot_disparity(self, mock_sns, mock_plt):
        self.visualizer.plot_disparity()
        mock_plt.figure.assert_called()
        mock_sns.barplot.assert_called()
        mock_plt.savefig.assert_called()

if __name__ == '__main__':
    # Add missing import for torch
    import torch
    
    unittest.main()
