"""
Prior knowledge integration module for protein interactions
"""

import numpy as np
import requests
import time
from .config import Config


class PriorKnowledgeLoader:
    """Handles loading prior biological knowledge from various databases"""
    
    def __init__(self):
        self.string_api_url = Config.STRING_API_URL
        
    def load_prior_knowledge(self, gene_list, use_real_data=None, min_confidence=None):
        """Load prior biological knowledge"""
        use_real_data = use_real_data if use_real_data is not None else Config.USE_REAL_PRIOR
        min_confidence = min_confidence or Config.STRING_MIN_CONFIDENCE
        
        print("Loading prior biological knowledge...")
        
        if not use_real_data:
            return self._load_simulated_knowledge(gene_list)
        
        try:
            edges, edge_weights = self._query_string_database(gene_list, min_confidence)
            if len(edges) > 0:
                print(f"Loaded {len(edge_weights)} real protein interactions from STRING")
                return edges, edge_weights
            else:
                print("No STRING interactions found, using simulated knowledge")
                return self._load_simulated_knowledge(gene_list)
                
        except Exception as e:
            print(f"Error loading real prior knowledge: {e}")
            print("Falling back to simulated knowledge")
            return self._load_simulated_knowledge(gene_list)
    
    def _query_string_database(self, gene_list, min_confidence):
        """Query STRING database for protein-protein interactions"""
        print(f"Querying STRING database for {len(gene_list)} genes...")
        
        # Limit genes to avoid timeout
        max_genes = min(500, len(gene_list))
        genes_subset = gene_list[:max_genes]
        identifiers = "%0d".join(genes_subset)
        
        # Build request
        request_url = f"{self.string_api_url}/tsv/network"
        params = Config.get_string_params()
        params["identifiers"] = identifiers
        
        print(f"Querying STRING for {len(genes_subset)} genes with confidence >= {min_confidence}")
        
        try:
            response = requests.get(request_url, params=params, timeout=Config.STRING_TIMEOUT)
            response.raise_for_status()
            
            # Parse response
            lines = response.text.strip().split('\n')
            
            if len(lines) <= 1:
                print("No interactions found in STRING")
                return np.array([[], []]).astype(int), np.array([])
            
            # Create gene mapping
            gene_to_idx = {gene: idx for idx, gene in enumerate(genes_subset)}
            
            edges = []
            edge_weights = []
            
            for line in lines[1:]:  # Skip header
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    gene1 = parts[0].split('.')[1] if '.' in parts[0] else parts[0]
                    gene2 = parts[1].split('.')[1] if '.' in parts[1] else parts[1]
                    confidence = float(parts[2]) / 1000.0
                    
                    # Map to indices
                    if gene1 in gene_to_idx and gene2 in gene_to_idx:
                        idx1, idx2 = gene_to_idx[gene1], gene_to_idx[gene2]
                        if idx1 != idx2:
                            edges.append([idx1, idx2])
                            edge_weights.append(confidence)
            
            if edges:
                edges = np.array(edges).T
                edge_weights = np.array(edge_weights)
                print(f"Successfully loaded {len(edge_weights)} STRING interactions")
            else:
                print("No valid interactions found after gene mapping")
                edges = np.array([[], []]).astype(int)
                edge_weights = np.array([])
            
            return edges, edge_weights
            
        except requests.exceptions.Timeout:
            print("STRING query timed out")
            return np.array([[], []]).astype(int), np.array([])
        except requests.exceptions.RequestException as e:
            print(f"STRING query failed: {e}")
            return np.array([[], []]).astype(int), np.array([])
    
    def _load_simulated_knowledge(self, gene_list):
        """Fallback simulated prior knowledge network"""
        print("Using simulated prior knowledge...")
        np.random.seed(42)
        n_genes = len(gene_list)
        
        # Create sparse network
        edge_prob = 0.05
        edges = []
        edge_weights = []
        
        for i in range(n_genes):
            for j in range(i+1, n_genes):
                if np.random.random() < edge_prob:
                    edges.append([i, j])
                    edge_weights.append(np.random.beta(2, 5))
        
        if edges:
            edges = np.array(edges).T
            edge_weights = np.array(edge_weights)
        else:
            edges = np.array([[], []]).astype(int)
            edge_weights = np.array([])
        
        print(f"Generated {len(edge_weights)} simulated prior knowledge edges")
        return edges, edge_weights
    
    def load_pathway_knowledge(self, gene_list, pathway_database="KEGG"):
        """Load pathway-based interactions (placeholder for future implementation)"""
        print(f"Pathway knowledge from {pathway_database} not yet implemented")
        return np.array([[], []]).astype(int), np.array([])
    
    def load_literature_knowledge(self, gene_list, database="PubMed"):
        """Load literature-based interactions (placeholder for future implementation)"""
        print(f"Literature knowledge from {database} not yet implemented")
        return np.array([[], []]).astype(int), np.array([])
