import pandas as pd
import numpy as np
from pathlib import Path
import pickle

import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import HeteroData

class GraphPipeline:
    def __init__(self):
        self.card_col = None
        self.email_col = None
        self.txid_to_idx = None
        self.card_to_idx = None
        self.email_to_idx =None
        self.address_to_idx =None
         
    def nodes_index_mapping(self, transaction_nodes, card_nodes, email_nodes, address_nodes):
        self.txid_to_idx = {txid: i for i, txid in enumerate(transaction_nodes["TransactionID"])}
        self.card_to_idx = {cardid: i for i, cardid in enumerate(card_nodes["CardID_encoded"])}
        self.email_to_idx = {emailid: i for i, emailid in enumerate(email_nodes["Email_encoded"])}
        self.address_to_idx = {addressid: i for i, addressid in enumerate(address_nodes["Address_encoded"])}

    def _build_card_features(self, dataframe, card_nodes):
        card_stats = dataframe.groupby("CardID_encoded").agg(
            card_tx_count=("TransactionID", "size"),
            card_amt_mean=("TransactionAmt", "mean"),
            card_amt_std=("TransactionAmt", "std"),
            card_amt_max=("TransactionAmt", "max"),
            card_n_addr=("Address_encoded", "nunique"),
            card_n_email=("Email_encoded", "nunique"),
        ).fillna(0.0)

        card_stats = card_stats.reindex(card_nodes["CardID_encoded"], fill_value=0.0).reset_index(drop=True)
        card_scaler = StandardScaler()
        card_stats_scaled = card_scaler.fit_transform(card_stats.values.astype(np.float32))
        card_features = torch.tensor(card_stats_scaled, dtype=torch.float)
        return card_features

    def _build_email_features(self, dataframe, email_nodes):
        email_stats = dataframe.groupby("Email_encoded").agg(
            email_tx_count=("TransactionID", "size"),
            email_amt_mean=("TransactionAmt", "mean"),
            email_amt_std=("TransactionAmt", "std"),
            email_amt_max=("TransactionAmt", "max"),
            email_n_cards=("CardID_encoded", "nunique"),
            email_n_addr=("Address_encoded", "nunique"),
        ).fillna(0.0)
        email_stats = email_stats.reindex(email_nodes["Email_encoded"], fill_value=0.0).reset_index(drop=True)
        email_scaler = StandardScaler()
        email_stats_scaled = email_scaler.fit_transform(email_stats.values.astype(np.float32))
        email_features = torch.tensor(email_stats_scaled, dtype=torch.float)
        return email_features

    def _build_address_features(self, dataframe, address_nodes):
        addr_stats = dataframe.groupby("Address_encoded").agg(
            addr_tx_count=("TransactionID", "size"),
            addr_amt_mean=("TransactionAmt", "mean"),
            addr_amt_std=("TransactionAmt", "std"),
            addr_amt_max=("TransactionAmt", "max"),
            addr_n_cards=("CardID_encoded", "nunique"),
            addr_n_email=("Email_encoded", "nunique"),
        ).fillna(0.0)
        addr_stats = addr_stats.reindex(address_nodes["Address_encoded"], fill_value=0.0).reset_index(drop=True)
        addr_scaler = StandardScaler()
        addr_stats_scaled = addr_scaler.fit_transform(addr_stats.values.astype(np.float32))
        addr_features = torch.tensor(addr_stats_scaled, dtype=torch.float)
        return addr_features
    
    def graph_building(self, transaction_data, transaction_node_features, transaction_nodes, card_nodes, email_nodes, address_nodes, label_df=None):
        graph = HeteroData()

        self.nodes_index_mapping(transaction_nodes, card_nodes, email_nodes, address_nodes)

        graph["Transaction"].num_nodes = len(transaction_nodes)
        graph["Transaction"].x = torch.tensor(transaction_node_features.values, dtype=torch.float)

        graph["Card"].num_nodes = len(card_nodes)
        graph["Card"].x = self._build_card_features(transaction_data, card_nodes)

        graph["Email"].num_nodes = len(email_nodes)
        graph["Email"].x = self._build_email_features(transaction_data, email_nodes)

        graph["Address"].num_nodes = len(address_nodes)
        graph["Address"].x = self._build_address_features(transaction_data, address_nodes)

        edge_tx_card = np.vstack([
            transaction_data["TransactionID"].map(self.txid_to_idx).values,
            transaction_data["CardID_encoded"].map(self.card_to_idx).values
        ])
        graph["Transaction", "uses", "Card"].edge_index  = torch.tensor(edge_tx_card, dtype =torch.long)
        graph["Card", "used_by", "Transaction"].edge_index = torch.tensor(edge_tx_card, dtype =torch.long).flip([0])
        
        edge_tx_email = np.vstack([
            transaction_data["TransactionID"].map(self.txid_to_idx).values,
            transaction_data["Email_encoded"].map(self.email_to_idx).values
        ])
        graph["Transaction", "has", "Email"].edge_index  = torch.tensor(edge_tx_email, dtype =torch.long)
        graph["Email", "used_by", "Transaction"].edge_index = torch.tensor(edge_tx_email, dtype =torch.long).flip([0])

        edge_tx_address = np.vstack([
            transaction_data["TransactionID"].map(self.txid_to_idx).values,
            transaction_data["Address_encoded"].map(self.address_to_idx).values
        ])
        graph["Transaction", "has", "Address"].edge_index  = torch.tensor(edge_tx_address, dtype =torch.long)
        graph["Address", "used_by", "Transaction"].edge_index = torch.tensor(edge_tx_address, dtype =torch.long).flip([0])
        
        if label_df is not None:
            label_map = label_df.set_index("TransactionID")["isFraud"].to_dict()
            tx_labels = [label_map[tid] for tid in transaction_nodes["TransactionID"]]
            graph["Transaction"].y = torch.tensor(tx_labels, dtype=torch.long)

        return graph
