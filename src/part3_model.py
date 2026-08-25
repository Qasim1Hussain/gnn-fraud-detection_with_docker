import torch 
import pickle
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv

import torch.nn.functional as F

class HeteroFraudGNN(nn.Module):
    def __init__( self,
        graph_metadata, transaction_in_channels, card_in_channels, 
        email_in_channels,  address_in_channels, hidden_channels=128,
        out_channels=128, num_classes=2,dropout=0.2,):

        super().__init__()
        self.projection = nn.ModuleDict({
            "Transaction": nn.Linear(transaction_in_channels, hidden_channels),
            "Card": nn.Linear(card_in_channels, hidden_channels),
            "Email": nn.Linear(email_in_channels, hidden_channels),
            "Address": nn.Linear(address_in_channels, hidden_channels),
        })

        self.conv1 = HeteroConv({
            edge_type: SAGEConv(hidden_channels, hidden_channels) for edge_type in graph_metadata[1]
        }, aggr='sum')
        

        self.conv2 = HeteroConv({
            edge_type: SAGEConv(hidden_channels, hidden_channels) for edge_type in graph_metadata[1]
        }, aggr="sum")

        self.norm1 = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_channels) for node_type in graph_metadata[0]
        })

        self.norm2 = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_channels) for node_type in graph_metadata[0]
        })

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    def _project_inputs(self, x_dict):
        projected ={}
        for node_type, x in x_dict.items():
            projected[node_type] = self.projection[node_type](x.float())
        return projected

    def forward(self, x_dict, edge_index_dict):
        x_dict = self._project_inputs(x_dict)

        residual = x_dict   
        
        out = self.conv1(x_dict, edge_index_dict)
        out = {node_type: self.norm1[node_type](value) for node_type, value in out.items()}
        out = { node_type: F.relu(value) + residual[node_type] for node_type, value in out.items() }

        out = { node_type: self.dropout(value) for node_type, value in out.items()}
        residual = out

        out = self.conv2(out, edge_index_dict)
        out = { node_type: self.norm2[node_type](value) for node_type, value in out.items() }
        out = { node_type: F.relu(value) + residual[node_type] for node_type, value in out.items() }

        return self.classifier(out["Transaction"])

def build_model(graph, hidden_channels =128, out_channels= 128, num_classes=2, dropout=0.2):
    model = HeteroFraudGNN(
        graph_metadata = graph.metadata(), 
        transaction_in_channels= graph["Transaction"].x.shape[1], 
        card_in_channels= graph["Card"].x.shape[1],
        email_in_channels= graph["Email"].x.shape[1],
        address_in_channels=graph["Address"].x.shape[1],
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_classes=num_classes,
        dropout=dropout
    )
    return model
