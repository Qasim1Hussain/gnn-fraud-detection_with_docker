from pathlib import Path
from .part1_preprocessingData import FeaturePipeline

import pickle

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
ARTIFACT_DIR = BASE_DIR / "artifacts"
PREDICTION_DIR = BASE_DIR / "prediction"
PREPROCESSOR_PATH = BASE_DIR / "generated_pipelines" / "preprocessing_pipeline.pkl"




def get_preprocessing_pipeline(path=PREPROCESSOR_PATH) -> FeaturePipeline:
    if path.exists():
        with open(path, 'rb') as f:
            return pickle.load(f)


pipeline = get_preprocessing_pipeline()

print(pipeline.transaction_node_features)