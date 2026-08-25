import pickle
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import torch.nn.functional as F

from .part0_filemerger import check_file_existence
from .part1_preprocessingData import FeaturePipeline
from .part2_graphConstruction import GraphPipeline
from .part3_model import build_model

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
ARTIFACT_DIR = BASE_DIR / "artifacts"
PREDICTION_DIR = BASE_DIR / "prediction"
PREPROCESSOR_PATH = BASE_DIR / "generated_pipelines" / "preprocessing_pipeline.pkl"
MODEL_WEIGHTS_PATH = ARTIFACT_DIR / "best_model.pt"
THRESHOLD = 0.6


def get_preprocessing_pipeline(path=PREPROCESSOR_PATH) -> FeaturePipeline:
    if path.exists():
        with open(path, 'rb') as f:
            return pickle.load(f)


def load_model(model, path=MODEL_WEIGHTS_PATH, device="cpu"):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    return model


def preprocessing_building_graph_rawdata_(input_transaction_data, feature_pipeline: FeaturePipeline):
    df = input_transaction_data.copy()
    if "isFraud" not in df.columns:
        df["isFraud"] = 0

    feature_pipeline.transform(df)
    transaction_data = feature_pipeline.get_complete_dataframe()
    transaction_node_features = feature_pipeline.get_transaction_node_features()

    transaction_nodes = feature_pipeline.transaction_data_nodes
    card_nodes = feature_pipeline.cards_data_nodes
    email_nodes = feature_pipeline.email_data_nodes
    address_nodes = feature_pipeline.address_data_nodes
    
    GP = GraphPipeline()
    graph= GP.graph_building(
        transaction_data = transaction_data,
        transaction_node_features = transaction_node_features,
        transaction_nodes = transaction_nodes,
        card_nodes = card_nodes,
        email_nodes = email_nodes,
        address_nodes = address_nodes,
        label_df = None
    )    

    return graph, transaction_nodes


def run_inference(input_transaction_data, THRESHOLD=THRESHOLD, device="cpu"):
    # Require the preprocessing pipeline to 
    feature_pipeline = get_preprocessing_pipeline()
    graph, transaction_nodes = preprocessing_building_graph_rawdata_(input_transaction_data, feature_pipeline)
    model = build_model(graph, hidden_channels=128, out_channels=128, num_classes=2, dropout=0.2)

    model = load_model(model, MODEL_WEIGHTS_PATH, device=device)
    model.to(device)
    graph = graph.to(device)
    model.eval()

    with torch.inference_mode():
        logits = model(graph.x_dict, graph.edge_index_dict)
        probs = F.softmax(logits, dim=1)[:,1]
        preds = (probs >= THRESHOLD).long()

    results = pd.DataFrame({
        "TransactionID": transaction_nodes["TransactionID"].values,
        "fraud_probability": probs.cpu().numpy(),
        "predicted_label": preds.cpu().numpy(),
    })
    return results

if __name__ == "__main__":
    check_file_existence(inference=True)
    transaction_data = DATASET_DIR / "new_transaction_data_inference.pkl"
    transaction_data = pd.read_pickle(transaction_data)
    results = run_inference(transaction_data, THRESHOLD=THRESHOLD)

    output_path = PREDICTION_DIR / "inference_results.csv"
    results.to_csv(output_path, index=False)
