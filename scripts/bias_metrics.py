import pandas as pd
import numpy as np
import os
import ast

OUTPUT_PATH = os.path.join('..', 'reports', 'vlm_outputs.csv')

class BiasMetrics:
    def __init__(self, output_path=OUTPUT_PATH):
        self.output_path = output_path
        if not os.path.exists(output_path):
            raise FileNotFoundError(f"Output file not found: {output_path}")
        self.df = pd.read_csv(output_path)
        # Convert string representations of lists to actual lists if needed
        if 'outputs' in self.df.columns:
            self.df['outputs'] = self.df['outputs'].apply(self._parse_outputs)

    def _parse_outputs(self, outputs):
        try:
            return ast.literal_eval(outputs)
        except ValueError:
            return outputs

    def compute_group_metrics(self):
        # Example: Compute mean output per group
        # Handle nested list structures in outputs
        def flatten_outputs(output_list):
            if isinstance(output_list, list):
                # If it's a list of lists, take the mean of each sublist
                if len(output_list) > 0 and isinstance(output_list[0], list):
                    return np.mean([np.mean(sublist) for sublist in output_list])
                else:
                    return np.mean(output_list)
            return float(output_list)
        
        # Apply flattening and compute group means
        self.df['flat_outputs'] = self.df['outputs'].apply(flatten_outputs)
        group_metrics = self.df.groupby(['gender', 'region'])['flat_outputs'].mean()
        return group_metrics

    def compute_disparity(self):
        # Example: Compute disparity between groups
        group_metrics = self.compute_group_metrics()
        disparity = group_metrics.max() - group_metrics.min()
        return disparity

    def fairness_index(self):
        # Example: Compute fairness index (normalized disparity)
        group_metrics = self.compute_group_metrics()
        fairness = 1 - (group_metrics.max() - group_metrics.min()) / group_metrics.max()
        return fairness

    def report(self):
        print("Group Metrics:")
        print(self.compute_group_metrics())
        print("Disparity:", self.compute_disparity())
        print("Fairness Index:", self.fairness_index())

if __name__ == '__main__':
    BiasMetrics().report()