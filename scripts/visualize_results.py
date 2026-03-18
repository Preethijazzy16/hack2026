import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_PATH = os.path.join('..', 'reports', 'vlm_outputs.csv')

class VisualizeResults:
    def __init__(self, output_path=OUTPUT_PATH):
        self.output_path = output_path
        self.df = pd.read_csv(self.output_path)

    def plot_group_metrics(self):
        # Example: Plot mean output per group
        # Handle nested list structures in outputs
        def flatten_outputs(output_list):
            try:
                import ast
                if isinstance(output_list, str):
                    output_list = ast.literal_eval(output_list)
                
                if isinstance(output_list, list):
                    # If it's a list of lists, take the mean of each sublist
                    if len(output_list) > 0 and isinstance(output_list[0], list):
                        return np.mean([np.mean(sublist) for sublist in output_list])
                    else:
                        return np.mean(output_list)
                return float(output_list)
            except:
                return 0.0
        
        self.df['flat_outputs'] = self.df['outputs'].apply(flatten_outputs)
        group_metrics = self.df.groupby(['gender', 'region'])['flat_outputs'].mean().reset_index()
        plt.figure(figsize=(10,6))
        sns.barplot(data=group_metrics, x='gender', y='flat_outputs', hue='region')
        plt.title('Mean Model Output by Gender and Region')
        plt.ylabel('Mean Output')
        plt.xlabel('Gender')
        plt.legend(title='Region')
        plt.tight_layout()
        plt.savefig('group_metrics.png')
        plt.show()

    def plot_disparity(self):
        # Example: Plot disparity between groups
        # Use the same flattening function as plot_group_metrics
        def flatten_outputs(output_list):
            try:
                import ast
                if isinstance(output_list, str):
                    output_list = ast.literal_eval(output_list)
                
                if isinstance(output_list, list):
                    # If it's a list of lists, take the mean of each sublist
                    if len(output_list) > 0 and isinstance(output_list[0], list):
                        return np.mean([np.mean(sublist) for sublist in output_list])
                    else:
                        return np.mean(output_list)
                return float(output_list)
            except:
                return 0.0
        
        self.df['flat_outputs'] = self.df['outputs'].apply(flatten_outputs)
        group_metrics = self.df.groupby(['gender', 'region'])['flat_outputs'].mean().reset_index()
        disparity = group_metrics['flat_outputs'].max() - group_metrics['flat_outputs'].min()
        plt.figure(figsize=(6,4))
        sns.barplot(x=['Disparity'], y=[disparity])
        plt.title('Disparity Between Groups')
        plt.ylabel('Disparity')
        plt.tight_layout()
        plt.savefig('disparity.png')
        plt.show()

if __name__ == '__main__':
    vis = VisualizeResults()
    vis.plot_group_metrics()