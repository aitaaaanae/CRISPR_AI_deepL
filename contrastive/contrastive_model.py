import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import pandas as pd
import sqlite3

# === Context-Aware Model ===
class ContextAwareGeneEncoder(nn.Module):
    def __init__(self, feature_dim, num_genes, embedding_dim=32, hidden_dim=64):
        super().__init__()
        self.gene_embeddings = nn.Embedding(num_genes, embedding_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim))
        self.combined_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim))
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, feature_dim))

    def forward(self, gene_indices, context_features):
        gene_emb = self.gene_embeddings(gene_indices)
        context_emb = self.context_encoder(context_features)
        combined = torch.cat([gene_emb, context_emb], dim=1)
        final_embedding = self.combined_encoder(combined)
        reconstructed = self.decoder(final_embedding)
        return final_embedding, reconstructed

# === Training with Prior Knowledge ===
def train_model_with_prior_knowledge(data, known_interactions, epochs=150, batch_size=512, lr=1e-3, prior_weight=0.1):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ContextAwareGeneEncoder(data['feature_dim'], len(data['genes'])).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    gene_indices = torch.tensor([e['gene_idx'] for e in data['experiments']], dtype=torch.long).to(device)
    features = torch.tensor(np.stack([e['features'] for e in data['experiments']]), dtype=torch.float32).to(device)

    dataset = torch.utils.data.TensorDataset(gene_indices, features)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Prepare known interaction index pairs
    pair_indices = torch.tensor([
        (data['gene_to_idx'][g1], data['gene_to_idx'][g2])
        for g1, g2 in known_interactions if g1 in data['gene_to_idx'] and g2 in data['gene_to_idx']
    ], dtype=torch.long).to(device)

    loss_log, recon_log, prior_log = [], [], []

    for epoch in range(epochs):
        model.train()
        epoch_loss, epoch_recon, epoch_prior = 0, 0, 0
        for gi, x in loader:
            emb, recon = model(gi, x)
            recon_loss = criterion(recon, x)

            prior_loss = 0
            if len(pair_indices) > 0:
                e1 = model.gene_embeddings(pair_indices[:, 0])
                e2 = model.gene_embeddings(pair_indices[:, 1])
                prior_loss = (1 - torch.cosine_similarity(e1, e2, dim=1)).mean()

            total = recon_loss + prior_weight * prior_loss
            optimizer.zero_grad(); total.backward(); optimizer.step()
            epoch_loss += total.item()
            epoch_recon += recon_loss.item()
            epoch_prior += prior_loss.item() if isinstance(prior_loss, torch.Tensor) else 0

        loss_log.append(epoch_loss)
        recon_log.append(epoch_recon)
        prior_log.append(epoch_prior)
        if epoch % 20 == 0:
            print(f"Epoch {epoch:03d} | Total: {epoch_loss:.4f} | Recon: {epoch_recon:.4f} | Prior: {epoch_prior:.4f}")

    print("✅ Training complete")
    gene_embeds = extract_gene_embeddings(model, data)
    return model, gene_embeds, {
        'total_losses': loss_log,
        'reconstruction_losses': recon_log,
        'prior_losses': prior_log
    }

# === Extract Embeddings ===
def extract_gene_embeddings(model, data):
    device = next(model.parameters()).device
    with torch.no_grad():
        feats = torch.tensor(np.stack([e['features'] for e in data['experiments']]), dtype=torch.float32).to(device)
        gene_ids = [e['gene_idx'] for e in data['experiments']]
        by_gene = defaultdict(list)
        for i, idx in enumerate(gene_ids):
            by_gene[idx].append(i)

        emb_mat = np.zeros((len(data['genes']), 32), dtype=np.float32)
        for gid in by_gene:
            gi = torch.tensor([gid] * len(by_gene[gid]), dtype=torch.long).to(device)
            xi = feats[by_gene[gid]]
            emb, _ = model(gi, xi)
            emb_mat[gid] = emb.mean(dim=0).cpu().numpy()
        return emb_mat

# === Pipeline Wrapper ===
def run_analysis_with_prior_knowledge(db_path, interaction_file, protein_coding_file, epochs=150, prior_weight=0.1):
    from ddram_loader import load_biological_interactions  # Optional fallback loader
    from contrastive_data_utils import load_and_preprocess_data  # You need to provide this

    print("📦 Loading data...")
    known = load_biological_interactions(interaction_file)
    data = load_and_preprocess_data(db_path, protein_coding_file)
    model, emb, losses = train_model_with_prior_knowledge(data, known, epochs=epochs, prior_weight=prior_weight)
    return {'model': model, 'embeddings': emb, 'loss_dict': losses, 'genes': data['genes'], 'data': data}

# === Plotting ===
def plot_training_curves(loss_dict):
    plt.figure(figsize=(12, 5))
    plt.plot(loss_dict['total_losses'], label='Total')
    plt.plot(loss_dict['reconstruction_losses'], label='Reconstruction')
    plt.plot(loss_dict['prior_losses'], label='Prior')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training Curve')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()
