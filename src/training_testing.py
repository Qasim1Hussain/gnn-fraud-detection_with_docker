
import torch 
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from .part3_model import build_model

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH= BASE_DIR / "artifacts" / "best_model.pt"
GRAPH_PATH = BASE_DIR/ "artifacts" / "graph.pkl"



class Trainer:
    def __init__(self, model, graph, device=None):
        self.model = model
        self.graph = graph
        self.device  = device or ("cuda"if torch.cuda.is_available() else "cpu")

        self.model = self.model.to(self.device)
        self.graph = self.graph.to(self.device)

        self.history = []
        self.best_model_state = None 
        self.best_val_auc = -np.inf

    def build_masks(self, train_size=0.7, val_size=0.15, seed=42):
        num_tx_nodes = self.graph["Transaction"].num_nodes
        train_size = int(train_size * num_tx_nodes)
        val_size = int(val_size * num_tx_nodes)

        generator = torch.Generator().manual_seed(seed)
        shuffled_idx = torch.randperm(num_tx_nodes, generator=generator)

        train_mask = torch.zeros(num_tx_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_tx_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_tx_nodes, dtype=torch.bool)

        train_mask[shuffled_idx[:train_size]] = True
        val_mask[shuffled_idx[train_size:train_size + val_size]] = True
        test_mask[shuffled_idx[train_size + val_size:]] = True

        self.graph["Transaction"].train_mask = train_mask
        self.graph["Transaction"].val_mask = val_mask
        self.graph["Transaction"].test_mask = test_mask  

        return train_mask, val_mask, test_mask

    def _get_class_weights(self):
        labels = self.graph["Transaction"].y
        postives= (labels == 1).sum().float()
        negatives = (labels == 0).sum().float()

        weights = torch.tensor([ 1, (negatives / postives) * 0.6],
                                dtype=torch.float,
                                device=self.device)
        weights = weights / weights.sum()
        return weights

    def train(self, epochs=30, lr=1e-3, weight_decay=1e-4, threshold=0.5, schedular_factor=0.5, schedular_patience=5):
        #self.build_masks()
        labels = self.graph["Transaction"].y
        train_mask = self.graph["Transaction"].train_mask
        val_mask = self.graph["Transaction"].val_mask

        class_weights = self._get_class_weights()
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights, reduction="mean")

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay,)
        schedular = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", 
                                                               factor=schedular_factor, 
                                                               patience=schedular_patience)
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()

            logits = self.model(self.graph.x_dict, self.graph.edge_index_dict)
            loss = criterion(logits[train_mask], labels[train_mask])
            loss.backward()
            optimizer.step()

            val_metrics = self.evaluate(split='val', threshold= threshold)
            schedular.step(val_metrics["roc_auc"])
            current_lr = optimizer.param_groups[0]['lr']

            epoch_metrics = {
                "epoch": epoch + 1,
                "loss": loss.item(),
                "lr": current_lr,
                **val_metrics,}
            
            self.history.append(epoch_metrics)

            if val_metrics["roc_auc"] > self.best_val_auc:
                self.best_val_auc = val_metrics["roc_auc"]
                self.best_model_state = self.model.state_dict()

            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {loss.item():.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | "
                f"Val Precision: {val_metrics['precision']:.4f} | "
                f"Val Recall: {val_metrics['recall']:.4f} | "
                f"Val ROC-AUC: {val_metrics['roc_auc']:.4f} | "
                f"LR: {current_lr:.6f}"
            )

        return self.history
    
    def evaluate(self, split, threshold=0.5):
        self.model.eval()
        if split=='train':
            mask = self.graph["Transaction"].train_mask
        elif split=='val':
            mask = self.graph["Transaction"].val_mask
        elif split=='test':
            mask = self.graph["Transaction"].test_mask
        else: 
            raise ValueError("Invalid split. Choose from 'train', 'val', or 'test'.")

        with torch.no_grad():
            logits = self.model(self.graph.x_dict, self.graph.edge_index_dict)
            probs = F.softmax(logits[mask], dim=1)[:, 1]
            preds = (probs > threshold).long()
            labels = self.graph["Transaction"].y[mask]

        y_true = labels.cpu().numpy()
        y_pred = preds.cpu().numpy()
        y_prob = probs.cpu().numpy()

        metrics = {}
        accuracy = (y_true == y_pred).mean()
        metrics["accuracy"] = accuracy
        metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
        metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)  

        return metrics

    def test(self, threshold=0.5, load_best=True):
        if load_best and self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        metrics = self.evaluate(split='test', threshold=threshold)

        self.model.eval()
        with torch.no_grad():
            test_mask = self.graph["Transaction"].test_mask
            logits = self.model(self.graph.x_dict, self.graph.edge_index_dict)
            probs = F.softmax(logits[test_mask], dim=1)[:, 1]
            preds = (probs > threshold).long()
            labels = self.graph["Transaction"].y[test_mask]

        y_true = labels.detach().cpu().numpy()
        y_pred = preds.detach().cpu().numpy()
        conf_matrix = confusion_matrix(y_true, y_pred)

        print("\nTest Results")
        print(f"Accuracy : {metrics['accuracy']:.4f}")
        print(f"F1       : {metrics['f1']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall   : {metrics['recall']:.4f}")
        print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
        print("Confusion Matrix:")
        print(conf_matrix)

        return metrics, conf_matrix

    def save_model(self, path, save_best=True):
        state_dict = self.best_model_state if save_best and self.best_model_state is not None else self.model.state_dict()
        torch.save(state_dict, path)

    def load_model(self, path):
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)

        
if __name__ == "__main__":
    graph = pickle.load(open(GRAPH_PATH, "rb"))
    if MODEL_PATH.exists():
        print("Model already exists in artifacts directory")
    else:
        print("Building, training and testing model")
        model = build_model(graph, hidden_channels=128, out_channels=128, num_classes=2, dropout=0.2)
        trainer = Trainer(model, graph)
        trainer.build_masks(train_size=0.7, val_size=0.15, seed=42)
        trainer.train(epochs=60, lr=1e-3, threshold=0.5)
        trainer.test(threshold=0.6)
        trainer.save_model(MODEL_PATH)
        print("Model saved in artifacts directory")