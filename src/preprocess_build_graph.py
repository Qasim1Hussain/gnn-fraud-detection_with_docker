import pickle
from pathlib import Path
import pandas as pd

from .part0_filemerger import check_file_existence
from .part1_preprocessingData import FeaturePipeline
from .part2_graphConstruction import GraphPipeline

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "dataset" / "merged_transaction_identity_data.pkl"
PIPELINE_PATH = BASE_DIR / "generated_pipelines" / "preprocessing_pipeline.pkl"
GRAPH_PATH = BASE_DIR / "artifacts" / "graph.pkl"


def save_pipeline(feature_pipeline):
    PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PIPELINE_PATH.open("wb") as f:
        pickle.dump(feature_pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pipeline():
    if PIPELINE_PATH.exists():
        with PIPELINE_PATH.open("rb") as f:
            return pickle.load(f)
    return None


def build_training_artifacts():
    print("Loading training data...")
    check_file_existence(inference=False)
    transaction_data_input = pd.read_pickle(DATA_PATH)

    feature_pipeline = load_pipeline()
    if feature_pipeline is not None:
        print("Preprocessing pipeline already exists in pipelines_src directory")
    else:
        print("Fitting preprocessing pipeline...")
        feature_pipeline = FeaturePipeline()
        feature_pipeline.fit(transaction_data_input)
        print("Saving preprocessing pipeline...")
        save_pipeline(feature_pipeline)

    if GRAPH_PATH.exists():
        print("Graph already exists in artifacts directory")
    else:
        print("Building graph...")
        graph_pipeline = GraphPipeline()
        transaction_data = feature_pipeline.get_complete_dataframe()

        label_df = transaction_data[["TransactionID", "isFraud"]].copy()
        graph= graph_pipeline.graph_building(
            transaction_data = transaction_data,
            transaction_node_features = feature_pipeline.get_transaction_node_features(),
            transaction_nodes = feature_pipeline.transaction_data_nodes,
            card_nodes = feature_pipeline.cards_data_nodes,
            email_nodes = feature_pipeline.email_data_nodes,
            address_nodes = feature_pipeline.address_data_nodes,
            label_df = label_df
        )
        print("Saving graph...")
        with GRAPH_PATH.open("wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)   

    print("Preprocessing and Building Graph Successfully Completed.")

if __name__ == "__main__":
    build_training_artifacts()
