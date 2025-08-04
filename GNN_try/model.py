"""
Graph Neural Network model for gene interaction prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling
from .config import Config


class GeneInteractionGNN(nn.Module):
    """
    Enhanced Graph Neural Network for gene interaction prediction
    """
    
    def __init__(self, input_dim, hidden_dim=None, num_layers=None, dropout=None):
        super(GeneInteractionGNN, self).__init__()
        
        # Use config defaults if not specified
        self.hidden_dim = hidden_dim or Config.HIDDEN_DIM
        self.num_layers = num_layers or Config.NUM_LAYERS
        self.dropout = dropout or Config.DROPOUT
        
        # GNN layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, self.hidden_dim))
        
        for _ in range(self.num_layers - 2):
            self.convs.append(GCNConv(self.hidden_dim, self.hidden_dim))
        
        self.convs.append(GCNConv(self.hidden_dim, self.hidden_dim))
        
        # Attention layer for interpretability
        self.attention = GATConv(self.hidden_dim, self.hidden_dim, heads=4, concat=False)
        
        # Link prediction head
        self.link_predictor = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 1)
        )
        
    def encode(self, x, edge_index):
        """Encode nodes to embeddings"""
        # GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Attention layer
        x = self.attention(x, edge_index)
        
        return x
    
    def decode(self, z, edge_index):
        """Decode edge probabilities from node embeddings"""
        row, col = edge_index
        edge_embeddings = torch.cat([z[row], z[col]], dim=1)
        return self.link_predictor(edge_embeddings).squeeze()
    
    def forward(self, x, edge_index):
        """Forward pass"""
        z = self.encode(x, edge_index)
        edge_probs = self.decode(z, edge_index)
        return z, edge_probs


class ModelTrainer:
    """Handles model training and evaluation"""
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or Config.DEVICE
        self.model.to(self.device)
        
    def train_model(self, data, epochs=None, lr=None):
        """Train the GNN model"""
        epochs = epochs or Config.EPOCHS
        lr = lr or Config.LEARNING_RATE
        
        print("Training enhanced GNN model...")
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        pos_edge_index = data.edge_index
        
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            
            # Generate negative edges
            neg_edge_index = negative_sampling(
                edge_index=pos_edge_index,
                num_nodes=data.x.size(0),
                num_neg_samples=pos_edge_index.size(1)
            )
            
            # Forward pass
            z, pos_pred = self.model(data.x, pos_edge_index)
            _, neg_pred = self.model(data.x, neg_edge_index)
            
            # Calculate loss
            pos_loss = F.binary_cross_entropy_with_logits(pos_pred, torch.ones_like(pos_pred))
            neg_loss = F.binary_cross_entropy_with_logits(neg_pred, torch.zeros_like(neg_pred))
            loss = pos_loss + neg_loss
            
            loss.backward()
            optimizer.step()
            
            if epoch % 50 == 0:
                print(f'Epoch {epoch}: Loss = {loss:.4f}')
        
        print("Training completed!")
        return self.model
    
    def evaluate_model(self, data, test_edges=None):
        """Evaluate model performance"""
        self.model.eval()
        with torch.no_grad():
            z, _ = self.model(data.x, data.edge_index)
            
            if test_edges is not None:
                # Evaluate on test edges
                pos_pred = self.model.decode(z, test_edges)
                # Could add more sophisticated evaluation here
                return pos_pred
            else:
                return z
