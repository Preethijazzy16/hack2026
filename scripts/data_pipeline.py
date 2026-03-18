import os
import pandas as pd
from typing import List, Dict

# Placeholder for FHIBE metadata CSV path
FHIBE_METADATA_PATH = os.path.join('..', 'data', 'fhibe_metadata.csv')

class FHIBEDataPipeline:
    def __init__(self, metadata_path: str = FHIBE_METADATA_PATH):
        self.metadata_path = metadata_path
        self.metadata = None

    def load_metadata(self):
        """Load FHIBE metadata CSV into a pandas DataFrame."""
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")
        self.metadata = pd.read_csv(self.metadata_path)
        return self.metadata

    def filter_by_attributes(self, filters: Dict[str, List]):
        """Filter metadata by specified attributes (e.g., gender, region)."""
        df = self.metadata.copy()
        for attr, values in filters.items():
            df = df[df[attr].isin(values)]
        return df

    def group_and_sample(self, group_by: List[str], n_samples: int = 10):
        """Group by attributes and sample n images per group."""
        grouped = self.metadata.groupby(group_by)
        samples = grouped.apply(lambda x: x.sample(min(len(x), n_samples)))
        return samples.reset_index(drop=True)

# Example usage
if __name__ == '__main__':
    pipeline = FHIBEDataPipeline()
    metadata = pipeline.load_metadata()
    # Filter for gender and region
    filtered = pipeline.filter_by_attributes({'gender': ['male', 'female'], 'region': ['Europe', 'Asia']})
    # Group and sample
    samples = pipeline.group_and_sample(['gender', 'region'], n_samples=5)
    print(samples.head())