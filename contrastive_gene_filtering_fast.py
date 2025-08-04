#!/usr/bin/env python3
"""
Context-Aware Gene Embeddings with Biological Prior Knowledge Regularization
"""

import pandas as pd
import numpy as np
import sqlite3
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
import json

warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

def load_protein_coding_genes(protein_coding_file):
    """Load protein-coding genes list"""
    try:
        protein_coding_df = pd.read_csv(protein_coding_file, sep='\t')
        if 'gene_symbol' in protein_coding_df.columns:
            protein_coding_genes = set(protein_coding_df['gene_symbol'].dropna())
        else:
            protein_coding_genes = set(protein_coding_df.iloc[:, 0].dropna())
        
        print(f"Loaded {len(protein_coding_genes)} protein-coding genes")
        return protein_coding_genes
    except Exception as e:
        print(f"Error loading protein-coding genes: {e}")
        return None

def load_cx_interactions_correct(cx_file):
    """
    Fixed CX loader for Cytoscape CX format
    """
    try:
        print(f"Loading CX file: {cx_file}")
        with open(cx_file, 'r') as f:
            cx_data = json.load(f)
        
        print(f"CX file loaded with {len(cx_data)} aspects")
        
        nodes = {}
        edges = []
        
        # Process each aspect
        for i, aspect in enumerate(cx_data):
            # Handle nodes
            if 'nodes' in aspect:
                nodes_list = aspect['nodes']
                print(f"Processing {len(nodes_list)} nodes")
                
                for node in nodes_list:
                    node_id = node.get('@id')
                    node_name = node.get('n')  # 'n' field contains the gene name
                    
                    if node_id is not None and node_name:
                        nodes[node_id] = str(node_name).strip()
                        
                print(f"Loaded {len(nodes)} nodes")
                if nodes:
                    # Show first few nodes
                    sample_nodes = list(nodes.items())[:5]
                    print("Sample nodes:", sample_nodes)
            
            # Handle edges
            elif 'edges' in aspect:
                edges_list = aspect['edges']
                print(f"Processing {len(edges_list)} edges")
                
                for edge in edges_list:
                    source_id = edge.get('s')
                    target_id = edge.get('t')
                    
                    if source_id is not None and target_id is not None:
                        edges.append((source_id, target_id))
                        
                print(f"Loaded {len(edges)} edges")
                if edges:
                    print("Sample edges:", edges[:5])
        
        # Convert edges to gene interactions
        gene_interactions = []
        missing_nodes = set()
        
        for source_id, target_id in edges:
            if source_id in nodes and target_id in nodes:
                gene1 = nodes[source_id]
                gene2 = nodes[target_id]
                
                if gene1 != gene2 and gene1 and gene2:
                    gene_interactions.append((gene1, gene2))
            else:
                if source_id not in nodes:
                    missing_nodes.add(source_id)
                if target_id not in nodes:
                    missing_nodes.add(target_id)
        
        if missing_nodes:
            print(f"Warning: {len(missing_nodes)} edge references to missing nodes")
        
        # Remove duplicates
        unique_interactions = []
        seen = set()
        
        for g1, g2 in gene_interactions:
            pair = tuple(sorted([g1, g2]))
            if pair not in seen:
                seen.add(pair)
                unique_interactions.append((g1, g2))
        
        print(f"✅ Loaded {len(unique_interactions)} unique gene interactions from CX file")
        
        if unique_interactions:
            print("Sample interactions:")
            for i, (g1, g2) in enumerate(unique_interactions[:5]):
                print(f"  {g1} - {g2}")
        
        return unique_interactions
        
    except Exception as e:
        print(f"Error parsing CX file: {e}")
        import traceback
        traceback.print_exc()
        return []

def load_tsv_interactions(interaction_file):
    """Safe TSV/CSV loader"""
    try:
        # Try different separators
        df = None
        for sep in ['\t', ',']:
            try:
                df = pd.read_csv(interaction_file, sep=sep)
                if len(df.columns) >= 2:
                    break
            except:
                continue
        
        if df is None or len(df.columns) < 2:
            print(f"Could not load file {interaction_file} or insufficient columns")
            return []
        
        print(f"Loaded file with {len(df)} rows and columns: {list(df.columns)}")
        
        # Handle column detection safely
        gene1_col = None
        gene2_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if any(term in col_lower for term in ['gene1', 'genea', 'protein1', 'source']):
                gene1_col = col
            elif any(term in col_lower for term in ['gene2', 'geneb', 'protein2', 'target']):
                gene2_col = col
        
        # Fallback to first two columns if no matches found
        if gene1_col is None or gene2_col is None:
            if len(df.columns) >= 2:
                gene1_col, gene2_col = df.columns[0], df.columns[1]
            else:
                print("Insufficient columns in file")
                return []
        
        print(f"Using columns: {gene1_col} and {gene2_col}")
        
        interactions = []
        for _, row in df.iterrows():
            gene1 = str(row[gene1_col]).strip()
            gene2 = str(row[gene2_col]).strip()
            
            if gene1 and gene2 and gene1 != 'nan' and gene2 != 'nan' and gene1 != gene2:
                interactions.append((gene1, gene2))
        
        # Remove duplicates
        unique_interactions = []
        seen = set()
        
        for g1, g2 in interactions:
            pair = tuple(sorted([g1, g2]))
            if pair not in seen:
                seen.add(pair)
                unique_interactions.append((g1, g2))
        
        print(f"Loaded {len(unique_interactions)} unique interactions from file")
        return unique_interactions
        
    except Exception as e:
        print(f"Error loading file: {e}")
        return []

def load_biological_interactions(interaction_file):
    """
    Fixed biological interactions loader
    """
    if interaction_file is None:
        return []
        
    print(f"Loading interactions from: {interaction_file}")
    
    try:
        # Force CX loading for .cx files to avoid TSV fallback issues
        if interaction_file.endswith('.cx') or interaction_file.endswith('.json'):
            return load_cx_interactions_correct(interaction_file)
        else:
            return load_tsv_interactions(interaction_file)
    except Exception as e:
        print(f"Error loading interactions from {interaction_file}: {e}")
        return []

def load_and_preprocess_data(db_path, protein_coding_file=None, limit=500000, min_gene_experiments=10):
    """Load data with protein-coding filter and enhanced metadata"""
    print("Loading experiment-level data...")
    
    conn = sqlite3.connect(db_path)
    
    # Load metadata
    base_path = db_path.replace('/database.db', '')
    df_comparisons = pd.read_csv(f"{base_path}/comparisons_metadata.csv.gz")
    df_experiments = pd.read_csv(f"{base_path}/experiments_metadata.csv.gz")
    
    # Load protein-coding genes
    protein_coding_genes = None
    if protein_coding_file:
        protein_coding_genes = load_protein_coding_genes(protein_coding_file)
    
    # Sample diverse experiments
    diverse_experiment_ids = set()
    
    if 'Treatment' in df_experiments.columns:
        treatment_groups = df_experiments.groupby('Treatment')
        for i, (treatment, group) in enumerate(treatment_groups):
            if i >= 10:
                break
            n_sample = min(15, len(group))
            if len(group) >= n_sample:
                sampled_ids = group.sample(n=n_sample, random_state=42)['Experiment ID']
                diverse_experiment_ids.update(sampled_ids)
    
    if diverse_experiment_ids:
        diverse_comparisons = df_comparisons[
            df_comparisons['Experiment ID'].isin(diverse_experiment_ids)
        ]
    else:
        diverse_comparisons = df_comparisons.sample(n=min(50000, len(df_comparisons)), random_state=42)
    
    # Load stat data
    comparison_ids = diverse_comparisons['Comparison ID'].tolist()
    if len(comparison_ids) > 10000:
        comparison_ids = comparison_ids[:10000]
    
    comparison_ids_str = ','.join([f"'{cid}'" for cid in comparison_ids])
    
    query = f"""
    SELECT * FROM stat 
    WHERE comparison_id IN ({comparison_ids_str})
    LIMIT {limit}
    """
    
    df_stat = pd.read_sql_query(query, conn)
    conn.close()
    
    # Merge with metadata
    df = df_stat.merge(df_comparisons, left_on="comparison_id", right_on="Comparison ID", how="left")
    df = df.merge(df_experiments, left_on="experiment_id", right_on="Experiment ID", how="left")
    
    # Filter to protein-coding genes
    if protein_coding_genes:
        before_filter = len(df)
        df = df[df['gene_id'].isin(protein_coding_genes)].copy()
        after_filter = len(df)
        print(f"Protein-coding filter: {before_filter} → {after_filter} rows ({after_filter/before_filter*100:.1f}%)")
    
    # Clean data
    df = df.dropna(subset=['gene_id', 'score']).copy()
    
    # Filter genes with enough experiments
    gene_counts = df['gene_id'].value_counts()
    valid_genes = set(gene_counts[gene_counts >= min_gene_experiments].index)
    df = df[df['gene_id'].isin(valid_genes)].copy()
    
    print(f"Final dataset: {len(df)} experiments, {df['gene_id'].nunique()} genes")
    
    if len(df) == 0:
        print("ERROR: No data remaining after filtering!")
        print("Try reducing min_gene_experiments parameter")
        return None
    
    # Core performance features
    performance_features = ['score']
    for col in ['fdr', 'pos_p', 'neg_p']:
        if col in df.columns and df[col].notna().sum() > len(df) * 0.5:
            performance_features.append(col)
    
    # Enhanced metadata features
    context_features = []
    encoders = {}
    
    categorical_mappings = [
        ('library', 'Library'),
        ('treatment', 'Treatment'), 
        ('cell_line', 'Cell line'),
        ('source', 'Source'),
        ('ko', 'KO'),
        ('contrast', 'Contrast'),
        ('timepoint', 'Timepoint'),
        ('control_treatment', 'ControlTreatment'),
        ('control_ko', 'ControlKO')
    ]
    
    for col_name, col_key in categorical_mappings:
        if col_key in df.columns and df[col_key].nunique() > 1:
            df[col_key] = df[col_key].fillna('Unknown')
            encoders[col_name] = LabelEncoder()
            df[f'{col_name}_encoded'] = encoders[col_name].fit_transform(df[col_key])
            context_features.append(f'{col_name}_encoded')
            print(f"  Encoded {col_key}: {df[col_key].nunique()} categories")
    
    numerical_mappings = [
        ('dose', 'Dose'),
        ('growth_inhibition', 'Growth inhibition %'),
        ('days_grown', 'Days grown'),
        ('control_dose', 'ControlDose'),
        ('control_growth_inhibition', 'ControlGrowth inhibition %'),
        ('control_days_grown', 'ControlDays grown'),
    ]
    
    for col_name, col_key in numerical_mappings:
        if col_key in df.columns:
            df[col_key] = pd.to_numeric(df[col_key], errors='coerce')
            if df[col_key].notna().sum() > len(df) * 0.5:
                df[col_key] = df[col_key].fillna(df[col_key].median())
                context_features.append(col_key)
                print(f"  Added numerical feature {col_key}")
    
    all_features = performance_features + context_features
    
    # Create feature matrix
    feature_matrix = df[all_features].fillna(0).values.astype(np.float32)
    scaler = StandardScaler()
    feature_matrix_scaled = scaler.fit_transform(feature_matrix)
    
    # Create gene vocabulary
    unique_genes = sorted(df['gene_id'].unique())
    gene_to_idx = {gene: idx for idx, gene in enumerate(unique_genes)}
    
    # Create experiment records
    gene_indices = df['gene_id'].map(gene_to_idx).values
    gene_ids = df['gene_id'].values
    
    experiments = [
        {
            'gene_idx': gene_indices[i],
            'gene_id': gene_ids[i],
            'features': feature_matrix_scaled[i]
        }
        for i in range(len(df))
    ]
    
    print(f"Created {len(experiments)} experiment records with {len(all_features)} features")
    
    return {
        'experiments': experiments,
        'genes': unique_genes,
        'gene_to_idx': gene_to_idx,
        'feature_dim': len(all_features),
        'performance_features': performance_features,
        'context_features': context_features
    }


def contrastive_loss(embeddings, pos_pairs, neg_pairs, margin=0.5):
    """
    Basic contrastive loss: pull positives together, push negatives apart.
    embeddings: [N_genes, D]
    pos_pairs, neg_pairs: list of (i, j) index pairs
    """
    cos = nn.CosineSimilarity(dim=1)
    loss = 0.0
    count = 0

    for i, j in pos_pairs:
        sim = cos(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0))
        loss += (1 - sim)  # want to maximize similarity
        count += 1

    for i, j in neg_pairs:
        sim = cos(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0))
        loss += torch.clamp(sim - margin, min=0)  # want to minimize similarity if too close
        count += 1

    return loss / count if count > 0 else torch.tensor(0.0, device=embeddings.device)


class ContextAwareGeneEncoder(nn.Module):
    """Context-aware gene encoder"""
    def __init__(self, feature_dim, num_genes, embedding_dim=8, hidden_dim=64):
        super().__init__()
        
        self.gene_embeddings = nn.Embedding(num_genes, embedding_dim)
        
        self.context_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.combined_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, gene_indices, context_features):
        gene_emb = self.gene_embeddings(gene_indices)
        context_emb = self.context_encoder(context_features)
        
        combined = torch.cat([gene_emb, context_emb], dim=1)
        final_embedding = self.combined_encoder(combined)
        reconstructed = self.decoder(final_embedding)
        
        return final_embedding, reconstructed

def train_model_with_prior_knowledge(data, known_interactions, epochs=100, batch_size=512, 
                                   learning_rate=0.0001, prior_weight=0.1):
    """Training with biological prior knowledge regularization"""
    print("Training with biological prior knowledge...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    experiments = data['experiments']
    num_genes = len(data['genes'])
    feature_dim = data['feature_dim']
    gene_to_idx = data['gene_to_idx']
    
    # Convert known interactions to gene index pairs
    valid_pairs = []
    for gene1, gene2 in known_interactions:
        if gene1 in gene_to_idx and gene2 in gene_to_idx:
            idx1, idx2 = gene_to_idx[gene1], gene_to_idx[gene2]
            valid_pairs.append((idx1, idx2))
    
    print(f"Using {len(valid_pairs)} known interactions for regularization")
    
    if len(valid_pairs) == 0:
        print("WARNING: No valid known interactions found! Training without prior knowledge.")
        prior_weight = 0
    
    model = ContextAwareGeneEncoder(feature_dim, num_genes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    # Prepare data
    gene_indices = torch.tensor([exp['gene_idx'] for exp in experiments], dtype=torch.long).to(device)
    features = torch.tensor(np.stack([exp['features'] for exp in experiments]), dtype=torch.float32).to(device)
    
    dataset = torch.utils.data.TensorDataset(gene_indices, features)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Convert known pairs to tensors for efficient computation
    if valid_pairs:
        pair_indices = torch.tensor(valid_pairs, dtype=torch.long).to(device)
    
    losses = []
    reconstruction_losses = []
    prior_losses = []
    contrastive_losses = []
    
    for epoch in range(epochs):
        model.train()
        epoch_recon_loss = 0
        epoch_prior_loss = 0
        num_batches = 0
        
        for batch_gene_indices, batch_features in dataloader:
            embeddings, reconstructed = model(batch_gene_indices, batch_features)
            
            # Main reconstruction loss
            reconstruction_loss = criterion(reconstructed, batch_features)


            contrastive = 0
            if prior_weight > 0 and valid_pairs:
                all_gene_embeddings = model.gene_embeddings.weight

                # Sample N random negative pairs
                N = min(5000, len(valid_pairs))  # match positives
                gene_indices_all = list(range(num_genes))
                neg_pairs = []
                while len(neg_pairs) < N:
                    a, b = np.random.choice(gene_indices_all, size=2, replace=False)
                    if (a, b) not in valid_pairs and (b, a) not in valid_pairs:
                        neg_pairs.append((a, b))

                contrastive = contrastive_loss(all_gene_embeddings, valid_pairs[:N], neg_pairs)
                contrastive_losses.append(contrastive.item() if isinstance(contrastive, torch.Tensor) else 0)




            # Final loss
            #total_loss = reconstruction_loss + prior_weight * contrastive

            
            # Prior knowledge regularization loss
            prior_loss = 0
            if prior_weight > 0 and valid_pairs:
                # Get all gene embeddings
                all_gene_embeddings = model.gene_embeddings.weight
                
                # Calculate similarity for known interacting pairs
                gene1_embeddings = all_gene_embeddings[pair_indices[:, 0]]
                gene2_embeddings = all_gene_embeddings[pair_indices[:, 1]]
                
                # Cosine similarity - encourage known pairs to be similar
                cos_similarities = torch.cosine_similarity(gene1_embeddings, gene2_embeddings, dim=1)
                
                # Loss: minimize (1 - cosine_similarity) = encourage similarity
                prior_loss = (1 - cos_similarities).mean()
            
            # Combined loss
            # total_loss = reconstruction_loss + prior_weight * prior_loss
            total_loss = reconstruction_loss + prior_weight * contrastive


            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            epoch_recon_loss += reconstruction_loss.item()
            epoch_prior_loss += prior_loss.item() if isinstance(prior_loss, torch.Tensor) else 0
            num_batches += 1
        
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_prior_loss = epoch_prior_loss / num_batches
        avg_total_loss = avg_recon_loss + prior_weight * avg_prior_loss
        avg_contrastive_loss 
        
        losses.append(avg_total_loss)
        reconstruction_losses.append(avg_recon_loss)
        prior_losses.append(avg_prior_loss)
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Total={avg_total_loss:.4f}, Recon={avg_recon_loss:.4f}, Prior={avg_prior_loss:.4f}")
    
    print("Training completed!")
    
    # Extract gene embeddings
    model.eval()
    with torch.no_grad():
        gene_to_experiments = defaultdict(list)
        for i, exp in enumerate(experiments):
            gene_to_experiments[exp['gene_idx']].append(i)
        
        gene_embeddings = np.zeros((num_genes, 8), dtype=np.float32)
        
        for gene_idx in range(num_genes):
            exp_indices = gene_to_experiments.get(gene_idx, [])
            if exp_indices:
                gene_tensor = torch.tensor([gene_idx] * len(exp_indices), dtype=torch.long).to(device)
                context_tensors = features[exp_indices]
                
                emb, _ = model(gene_tensor, context_tensors)
                avg_embedding = emb.mean(dim=0).cpu().numpy()
                gene_embeddings[gene_idx] = avg_embedding
    
    
    return model, gene_embeddings, {
    'total_losses': losses,
    'reconstruction_losses': reconstruction_losses,
    'contrastive_losses': contrastive_losses
    }


def plot_training_curves(loss_dict):
    """Plot training curves showing both reconstruction and prior losses"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Total loss
    ax1.plot(loss_dict['total_losses'], label='Total Loss')
    ax1.plot(loss_dict['reconstruction_losses'], label='Reconstruction Loss')
    ax1.set_title('Training Losses')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Prior loss
    ax2.plot(loss_dict['contrastive_losses'], label='Contrastive Loss', color='orange')
    ax2.set_title('Biological Contrastive Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Contrastive Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def evaluate_known_interactions(embeddings, genes, known_interactions, top_k=10):
    """Evaluate how well known interactions are captured"""
    print("Evaluating known biological interactions...")
    
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    
    similarities = []
    valid_pairs = []
    
    for gene1, gene2 in known_interactions:
        if gene1 in gene_to_idx and gene2 in gene_to_idx:
            idx1, idx2 = gene_to_idx[gene1], gene_to_idx[gene2]
            sim = cosine_similarity(embeddings[idx1:idx1+1], embeddings[idx2:idx2+1])[0, 0]
            similarities.append(sim)
            valid_pairs.append((gene1, gene2, sim))
    
    if similarities:
        similarities = np.array(similarities)
        print(f"Known interactions similarity: {similarities.mean():.3f} ± {similarities.std():.3f}")
        print(f"Range: {similarities.min():.3f} to {similarities.max():.3f}")
        
        # Show top similar known pairs
        valid_pairs.sort(key=lambda x: x[2], reverse=True)
        print(f"\nTop {min(top_k, len(valid_pairs))} known interactions by similarity:")
        for i, (g1, g2, sim) in enumerate(valid_pairs[:top_k], 1):
            print(f"  {i:2d}. {g1} - {g2}: {sim:.3f}")
        
        return similarities.mean()
    else:
        print("No valid known interactions found in dataset")
        return None

def find_similar_genes(gene_name, embeddings, genes, top_k=10):
    """Find similar genes to a query gene"""
    if gene_name not in genes:
        print(f"Gene {gene_name} not found in dataset")
        return []
    
    gene_idx = genes.index(gene_name)
    similarities = cosine_similarity(embeddings[gene_idx:gene_idx+1], embeddings)[0]
    
    gene_sims = [(genes[i], similarities[i]) for i in range(len(genes)) if i != gene_idx]
    gene_sims.sort(key=lambda x: x[1], reverse=True)
    return gene_sims[:top_k]

def find_novel_interactions(embeddings, genes, known_interactions=None, top_k=20, min_similarity=0.9):
    """Find novel gene interactions, excluding known ones"""
    print("Finding novel interactions...")
    
    # Create set of known pairs for faster lookup
    known_pairs = set()
    if known_interactions:
        for g1, g2 in known_interactions:
            known_pairs.add((g1, g2))
            known_pairs.add((g2, g1))  # Both directions
    
    similarities = cosine_similarity(embeddings)
    
    novel_pairs = []
    for i in range(len(genes)):
        for j in range(i+1, len(genes)):
            gene1, gene2 = genes[i], genes[j]
            
            # Skip if this is a known interaction
            if (gene1, gene2) in known_pairs:
                continue
                
            sim = similarities[i, j]
            if sim > min_similarity:
                novel_pairs.append((gene1, gene2, sim))
    
    novel_pairs.sort(key=lambda x: x[2], reverse=True)
    
    print(f"Found {len(novel_pairs)} novel high-similarity pairs (excluding known interactions)")
    print(f"Top {min(top_k, len(novel_pairs))} novel interactions:")
    for i, (g1, g2, sim) in enumerate(novel_pairs[:top_k], 1):
        print(f"  {i:2d}. {g1} - {g2}: {sim:.3f}")
    
    return novel_pairs[:top_k]

def run_analysis_with_prior_knowledge(db_path, interaction_file, protein_coding_file=None, 
                                    epochs=150, limit=500000, prior_weight=0.1, min_gene_experiments=10):
    """Run complete analysis with biological prior knowledge"""
    print("="*70)
    print("CONTEXT-AWARE ANALYSIS WITH BIOLOGICAL PRIOR KNOWLEDGE")
    print("="*70)
    
    # Load biological interactions
    known_interactions = load_biological_interactions(interaction_file)
    
    if not known_interactions:
        print("WARNING: No biological interactions loaded! Continuing without prior knowledge.")
        prior_weight = 0
    
    # Load and preprocess data
    data = load_and_preprocess_data(db_path, protein_coding_file, limit, min_gene_experiments)
    
    if data is None:
        print("ERROR: Data loading failed!")
        return None
    
    # Train model with prior knowledge
    model, embeddings, loss_dict = train_model_with_prior_knowledge(
        data, known_interactions, epochs=epochs, prior_weight=prior_weight
    )
    
    # Plot training curves
    plot_training_curves(loss_dict)
    
    # Evaluate known interactions
    if known_interactions:
        avg_known_similarity = evaluate_known_interactions(embeddings, data['genes'], known_interactions)
    
    # Find novel interactions
    novel_pairs = find_novel_interactions(embeddings, data['genes'], known_interactions)
    
    return {
        'data': data,
        'model': model,
        'embeddings': embeddings,
        'genes': data['genes'],
        'known_interactions': known_interactions,
        'novel_interactions': novel_pairs,
        'loss_dict': loss_dict
    }

# Example usage:
if __name__ == "__main__":
    # Example paths - update as needed
    db_path = "/path/to/your/database.db"
    interaction_file = "/path/to/interactions.cx"
    protein_coding_file = "protein-coding-genes.tsv.gz"
    
    # Run analysis
    results = run_analysis_with_prior_knowledge(
        db_path=db_path,
        interaction_file=interaction_file,
        protein_coding_file=protein_coding_file,
        epochs=50,
        prior_weight=0.1,
        min_gene_experiments=5
    )
    
    if results:
        print("Analysis completed successfully!")
    else:
        print("Analysis failed")