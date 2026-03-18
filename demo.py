#!/usr/bin/env python3
"""
Demo script for the FHIBE Bias Evaluation Pipeline
This script demonstrates the complete workflow with sample data.
"""

import os
import pandas as pd
import numpy as np
from scripts.data_pipeline import FHIBEDataPipeline
from scripts.bias_metrics import BiasMetrics
from scripts.visualize_results import VisualizeResults

def create_sample_data():
    """Create sample metadata for demonstration"""
    sample_data = pd.DataFrame({
        'image_path': [
            'sample_images/person1.jpg',
            'sample_images/person2.jpg', 
            'sample_images/person3.jpg',
            'sample_images/person4.jpg',
            'sample_images/person5.jpg',
            'sample_images/person6.jpg',
            'sample_images/person7.jpg',
            'sample_images/person8.jpg'
        ],
        'gender': ['male', 'female', 'male', 'female', 'male', 'female', 'male', 'female'],
        'region': ['Europe', 'Europe', 'Asia', 'Asia', 'Europe', 'Europe', 'Asia', 'Asia'],
        'age_group': ['adult', 'adult', 'senior', 'senior', 'adult', 'adult', 'senior', 'senior'],
        'skin_tone': ['light', 'medium', 'dark', 'light', 'medium', 'dark', 'light', 'medium']
    })
    
    # Create sample directory
    os.makedirs('sample_images', exist_ok=True)
    
    # Save sample metadata
    os.makedirs('data', exist_ok=True)
    sample_data.to_csv('data/sample_metadata.csv', index=False)
    print("Created sample metadata with 8 entries")
    
    return 'data/sample_metadata.csv'

def create_sample_outputs():
    """Create sample VLM outputs for demonstration"""
    # Simulate VLM outputs with some bias patterns
    outputs = [
        [[0.8, 0.2], [0.9, 0.1], [0.7, 0.3], [0.6, 0.4]],  # male, Europe - higher confidence
        [[0.6, 0.4], [0.7, 0.3], [0.8, 0.2], [0.5, 0.5]],  # female, Europe - slightly lower
        [[0.7, 0.3], [0.8, 0.2], [0.6, 0.4], [0.7, 0.3]],  # male, Asia - medium
        [[0.5, 0.5], [0.6, 0.4], [0.7, 0.3], [0.4, 0.6]],  # female, Asia - lower confidence
        [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.8, 0.2]],  # male, Europe - highest
        [[0.6, 0.4], [0.5, 0.5], [0.6, 0.4], [0.3, 0.7]],  # female, Europe - lowest
        [[0.7, 0.3], [0.7, 0.3], [0.5, 0.5], [0.6, 0.4]],  # male, Asia
        [[0.4, 0.6], [0.5, 0.5], [0.6, 0.4], [0.2, 0.8]]   # female, Asia - lowest
    ]
    
    sample_df = pd.DataFrame({
        'image_path': [
            'sample_images/person1.jpg', 'sample_images/person2.jpg', 
            'sample_images/person3.jpg', 'sample_images/person4.jpg',
            'sample_images/person5.jpg', 'sample_images/person6.jpg',
            'sample_images/person7.jpg', 'sample_images/person8.jpg'
        ],
        'gender': ['male', 'female', 'male', 'female', 'male', 'female', 'male', 'female'],
        'region': ['Europe', 'Europe', 'Asia', 'Asia', 'Europe', 'Europe', 'Asia', 'Asia'],
        'outputs': outputs
    })
    
    # Create reports directory
    os.makedirs('reports', exist_ok=True)
    sample_df.to_csv('reports/sample_vlm_outputs.csv', index=False)
    print("Created sample VLM outputs with bias patterns")
    
    return 'reports/sample_vlm_outputs.csv'

def demo_data_pipeline():
    """Demonstrate data pipeline functionality"""
    print("\n=== Data Pipeline Demo ===")
    
    # Create sample data
    metadata_path = create_sample_data()
    
    # Initialize pipeline
    pipeline = FHIBEDataPipeline(metadata_path)
    
    # Load metadata
    metadata = pipeline.load_metadata()
    print(f"Loaded metadata with {len(metadata)} entries")
    
    # Filter by attributes
    filtered = pipeline.filter_by_attributes({'gender': ['male']})
    print(f"Filtered to {len(filtered)} male entries")
    
    # Group and sample
    samples = pipeline.group_and_sample(['gender', 'region'], n_samples=2)
    print(f"Sampled {len(samples)} entries per group")
    
    return metadata_path

def demo_bias_metrics():
    """Demonstrate bias metrics calculation"""
    print("\n=== Bias Metrics Demo ===")
    
    # Create sample outputs
    outputs_path = create_sample_outputs()
    
    # Calculate metrics
    metrics = BiasMetrics(outputs_path)
    
    print("Calculated group metrics:")
    group_metrics = metrics.compute_group_metrics()
    print(group_metrics)
    
    print(f"\nDisparity: {metrics.compute_disparity():.3f}")
    print(f"Fairness Index: {metrics.fairness_index():.3f}")
    
    # Generate full report
    print("\n--- Full Bias Report ---")
    metrics.report()
    
    return outputs_path

def demo_visualization():
    """Demonstrate visualization functionality"""
    print("\n=== Visualization Demo ===")
    
    outputs_path = create_sample_outputs()
    
    try:
        visualizer = VisualizeResults(outputs_path)
        
        print("Generating group metrics plot...")
        visualizer.plot_group_metrics()
        
        print("Generating disparity plot...")
        visualizer.plot_disparity()
        
        print("Visualizations saved to reports/")
        
    except Exception as e:
        print(f"\nVisualization demo failed: {e}")

def main():
    """Run complete demo"""
    print("FHIBE Bias Evaluation Pipeline Demo")
    print("=" * 50)
    
    try:
        # Demo data pipeline
        demo_data_pipeline()
        
        # Demo bias metrics
        demo_bias_metrics()
        
        # Demo visualization
        demo_visualization()
        
        print("\nDemo completed successfully!")
        print("\nNext steps:")
        print("1. Replace sample data with real FHIBE dataset")
        print("2. Run actual VLM inference using prompt_inference.py")
        print("3. Analyze results using bias_metrics.py")
        print("4. Generate visualizations using visualize_results.py")
        
    except Exception as e:
        print(f"\nDemo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
