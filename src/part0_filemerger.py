import pickle
from pathlib import Path
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"

def get_new_transaction_data_inference():
    transaction_data_path = DATASET_DIR / "test_transaction.csv"
    identity_data_path =  DATASET_DIR / "test_identity.csv"
    output_path = DATASET_DIR / "new_transaction_data_inference.pkl"

    transaction_data = pd.read_csv(transaction_data_path)
    identity_data = pd.read_csv(identity_data_path)
    transaction_data = pd.merge(transaction_data, identity_data, on="TransactionID", how="left")

    with open(output_path, "wb") as f:
        pickle.dump(transaction_data, f,protocol=pickle.HIGHEST_PROTOCOL ) 

def get_merged_transaction_identity_data():

    transaction_data_path = DATASET_DIR / "train_transaction.csv"
    identity_data_path =  DATASET_DIR / "train_identity.csv"
    output_path = DATASET_DIR / "merged_transaction_identity_data.pkl"

    transaction_data = pd.read_csv(transaction_data_path)
    identity_data = pd.read_csv(identity_data_path)
    transaction_data = pd.merge(transaction_data, identity_data, on="TransactionID", how="left")
    
    with open(output_path, "wb") as f:
        pickle.dump(transaction_data, f, protocol=pickle.HIGHEST_PROTOCOL) 


def check_file_existence(inference=False):
    # Getting the merged transaction and identity data
    if inference:
        output_path = DATASET_DIR / "new_transaction_data_inference.pkl"
        if not output_path.exists():
            get_new_transaction_data_inference()


    output_path = DATASET_DIR / "merged_transaction_identity_data.pkl"
    if not output_path.exists():
        get_merged_transaction_identity_data()
