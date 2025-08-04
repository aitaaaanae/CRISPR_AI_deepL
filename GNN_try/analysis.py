"""
Gene analysis and interaction prediction functions
"""

import numpy as np
import torch
from .config import Config


class GeneAnalyzer:
    """Handles gene-specific analysis and interaction prediction"""
    
    def __init__(self, model, gene_list, gene_to_idx, device=None):
        self.model = model
        self.gene_list = gene_list
        self.gene_to_idx = gene_to_idx
        self.device = device or Config.DEVICE
        
    def predict_interactions(self, data, gene_pairs=None, top_k=None):
        """Predict gene interactions"""
        top_k = top_k or Config.TOP_INTERACTIONS
        
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        self.model.eval()
        with torch.no_grad():
            z, _ = self.model(data.x, data.edge_index)
            
            if gene_pairs is None:
                # Predict all possible pairs
                n_genes = len(self.gene_list)
                all_pairs = []
                all_scores = []
                
                # Memory efficient batching
                batch_size = Config.BATCH_SIZE
                for i in range(0, n_genes, batch_size):
                    end_i = min(i + batch_size, n_genes)
                    for j in range(i, n_genes, batch_size):
                        end_j = min(j + batch_size, n_genes)
                        
                        pairs = []
                        for gi in range(i, end_i):
                            for gj in range(max(j, gi+1), end_j):
                                pairs.append([gi, gj])
                        
                        if pairs:
                            batch_edge_index = torch.LongTensor(pairs).T.to(self.device)
                            batch_scores = self.model.decode(z, batch_edge_index)
                            
                            all_pairs.extend(pairs)
                            all_scores.extend(batch_scores.cpu().numpy())
                
                # Get top predictions
                all_scores = np.array(all_scores)
                top_indices = np.argsort(all_scores)[-top_k:][::-1]
                
                results = []
                for idx in top_indices:
                    gene1_idx, gene2_idx = all_pairs[idx]
                    results.append({
                        'gene1': self.gene_list[gene1_idx],
                        'gene2': self.gene_list[gene2_idx],
                        'interaction_score': float(all_scores[idx]),
                        'confidence': 'high' if all_scores[idx] > 0.5 else 'medium'
                    })
                
                return results
            else:
                # Predict specific gene pairs
                results = []
                for gene1, gene2 in gene_pairs:
                    if gene1 in self.gene_to_idx and gene2 in self.gene_to_idx:
                        idx1, idx2 = self.gene_to_idx[gene1], self.gene_to_idx[gene2]
                        edge_index = torch.LongTensor([[idx1], [idx2]]).to(self.device)
                        score = self.model.decode(z, edge_index).item()
                        
                        results.append({
                            'gene1': gene1,
                            'gene2': gene2,
                            'interaction_score': score,
                            'confidence': 'high' if score > 0.5 else 'medium'
                        })
                
                return results
    
    def get_gene_embeddings(self, data):
        """Get learned gene embeddings"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        self.model.eval()
        with torch.no_grad():
            z, _ = self.model(data.x, data.edge_index)
            embeddings = z.cpu().numpy()
        
        return dict(zip(self.gene_list, embeddings))
    
    def find_similar_genes(self, data, query_gene, top_k=None):
        """Find genes similar to a query gene based on learned embeddings"""
        top_k = top_k or Config.TOP_SIMILAR_GENES
        
        embeddings = self.get_gene_embeddings(data)
        
        if query_gene not in embeddings:
            raise ValueError(f"Gene {query_gene} not found in the dataset")
        
        query_embedding = embeddings[query_gene]
        similarities = {}
        
        for gene, embedding in embeddings.items():
            if gene != query_gene:
                # Cosine similarity
                similarity = np.dot(query_embedding, embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                )
                similarities[gene] = similarity
        
        # Return top similar genes
        sorted_genes = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
        return sorted_genes[:top_k]
    
    def analyze_gene(self, data, gene_name, top_k=None):
        """Comprehensive analysis of a specific gene"""
        top_k = top_k or Config.TOP_SIMILAR_GENES
        
        if gene_name not in self.gene_list:
            available_genes = [g for g in self.gene_list if gene_name.upper() in g.upper()][:10]
            print(f"Gene '{gene_name}' not found in dataset.")
            if available_genes:
                print(f"Similar genes available: {available_genes}")
            return None
        
        print(f"Analyzing gene: {gene_name}")
        print("-" * 50)
        
        # Find similar genes
        print("Similar genes (based on experimental behavior):")
        similar_genes = self.find_similar_genes(data, gene_name, top_k=top_k)
        for i, (gene, similarity) in enumerate(similar_genes, 1):
            print(f"{i:2d}. {gene}: similarity = {similarity:.3f}")
        
        # Find predicted interactions
        print(f"\nPredicted interactions involving {gene_name}:")
        all_interactions = self.predict_interactions(data, top_k=1000)
        
        # Filter for interactions involving our gene
        relevant_interactions = [
            interaction for interaction in all_interactions
            if gene_name in [interaction['gene1'], interaction['gene2']]
        ]
        
        for i, interaction in enumerate(relevant_interactions[:top_k], 1):
            partner = interaction['gene2'] if interaction['gene1'] == gene_name else interaction['gene1']
            print(f"{i:2d}. {gene_name} <-> {partner}: Score = {interaction['interaction_score']:.3f}")
        
        results = {
            'gene': gene_name,
            'similar_genes': similar_genes,
            'predicted_interactions': relevant_interactions[:top_k],
            'num_similar': len(similar_genes),
            'num_interactions': len(relevant_interactions)
        }
        
        return results
    
    def batch_analyze_genes(self, data, gene_list, top_k=None):
        """Analyze multiple genes in batch"""
        top_k = top_k or 15
        print(f"Batch analyzing {len(gene_list)} genes...")
        
        batch_results = {}
        
        for i, gene in enumerate(gene_list, 1):
            print(f"\nAnalyzing gene {i}/{len(gene_list)}: {gene}")
            
            try:
                analysis = self.analyze_gene(data, gene, top_k=top_k)
                if analysis:
                    batch_results[gene] = analysis
                    print(f"  Found {analysis['num_similar']} similar genes, {analysis['num_interactions']} interactions")
                else:
                    print(f"  Gene {gene} not found in dataset")
                    
            except Exception as e:
                print(f"  Error analyzing {gene}: {e}")
        
        print(f"\nBatch analysis complete! Successfully analyzed {len(batch_results)} genes.")
        return batch_results
    
    def find_pathway_interactions(self, data, gene_list, pathway_name="Custom Pathway"):
        """Find interactions within a specific pathway or gene set"""
        print(f"Finding interactions within {pathway_name}...")
        
        # Filter genes that are in our dataset
        available_genes = [gene for gene in gene_list if gene in self.gene_list]
        missing_genes = [gene for gene in gene_list if gene not in self.gene_list]
        
        print(f"Pathway genes in dataset: {len(available_genes)}/{len(gene_list)}")
        if missing_genes:
            print(f"Missing genes: {missing_genes[:5]}{'...' if len(missing_genes) > 5 else ''}")
        
        # Get all predicted interactions
        all_interactions = self.predict_interactions(data, top_k=5000)
        
        # Filter for interactions within the pathway
        pathway_interactions = []
        for interaction in all_interactions:
            if (interaction['gene1'] in available_genes and 
                interaction['gene2'] in available_genes):
                pathway_interactions.append(interaction)
        
        print(f"Found {len(pathway_interactions)} interactions within {pathway_name}")
        
        # Sort by interaction score
        pathway_interactions.sort(key=lambda x: x['interaction_score'], reverse=True)
        
        # Display top interactions
        print(f"\nTop 10 interactions within {pathway_name}:")
        for i, interaction in enumerate(pathway_interactions[:10], 1):
            print(f"{i:2d}. {interaction['gene1']} <-> {interaction['gene2']}: "
                  f"Score = {interaction['interaction_score']:.3f}")
        
        return pathway_interactions
    
    def compare_conditions(self, data, gene_name, condition_genes_dict):
        """Compare how a gene behaves across different experimental conditions"""
        print(f"Comparing {gene_name} across different conditions...")
        
        if gene_name not in self.gene_list:
            print(f"Gene {gene_name} not found in dataset")
            return None
        
        condition_results = {}
        
        for condition, condition_genes in condition_genes_dict.items():
            print(f"\nAnalyzing {condition}...")
            
            # Find interactions between our gene and condition-specific genes
            available_condition_genes = [g for g in condition_genes if g in self.gene_list]
            
            if not available_condition_genes:
                print(f"  No genes from {condition} found in dataset")
                continue
            
            # Get all interactions for our gene
            all_interactions = self.predict_interactions(data, top_k=2000)
            
            # Filter for interactions with condition genes
            condition_interactions = [
                interaction for interaction in all_interactions
                if ((interaction['gene1'] == gene_name and interaction['gene2'] in available_condition_genes) or
                    (interaction['gene2'] == gene_name and interaction['gene1'] in available_condition_genes))
            ]
            
            condition_results[condition] = {
                'interactions': condition_interactions[:10],  # Top 10
                'num_interactions': len(condition_interactions),
                'avg_score': np.mean([i['interaction_score'] for i in condition_interactions]) if condition_interactions else 0
            }
            
            print(f"  Found {len(condition_interactions)} interactions with {condition} genes")
            if condition_interactions:
                print(f"  Average interaction score: {condition_results[condition]['avg_score']:.3f}")
        
        return condition_results
