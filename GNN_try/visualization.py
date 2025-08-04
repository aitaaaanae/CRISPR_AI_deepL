"""
Visualization functions for gene interaction networks
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from .config import Config


class NetworkVisualizer:
    """Handles network visualization and plotting"""
    
    def __init__(self, analyzer):
        self.analyzer = analyzer
        
    def visualize_gene_network(self, data, gene_name, top_k=10):
        """Create enhanced network visualization around a gene"""
        try:
            # Get gene analysis
            analysis = self.analyzer.analyze_gene(data, gene_name, top_k=top_k)
            if analysis is None:
                return
            
            # Create enhanced network
            G = nx.Graph()
            G.add_node(gene_name, color='red', size=1200, type='query')  # Central gene
            
            # Add similar genes (blue nodes)
            for gene, similarity in analysis['similar_genes'][:8]:
                G.add_node(gene, color='lightblue', size=600, type='similar')
                G.add_edge(gene_name, gene, weight=similarity, type='similar', color='blue')
            
            # Add interaction partners (green nodes)
            for interaction in analysis['predicted_interactions'][:8]:
                partner = interaction['gene2'] if interaction['gene1'] == gene_name else interaction['gene1']
                if partner not in G.nodes():
                    G.add_node(partner, color='lightgreen', size=600, type='interaction')
                G.add_edge(gene_name, partner, weight=interaction['interaction_score'], 
                          type='interaction', color='green')
            
            # Enhanced plotting
            plt.figure(figsize=Config.FIGURE_SIZE)
            pos = nx.spring_layout(G, k=3, iterations=100, seed=Config.NETWORK_LAYOUT_SEED)
            
            # Draw nodes with different colors and sizes
            node_colors = [G.nodes[node].get('color', 'gray') for node in G.nodes()]
            node_sizes = [G.nodes[node].get('size', 400) for node in G.nodes()]
            
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, 
                                  alpha=0.8, edgecolors='black', linewidths=1)
            
            # Draw labels with better formatting
            labels = {node: node if len(node) <= 8 else node[:8]+'...' for node in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels, font_size=9, font_weight='bold')
            
            # Draw edges with different styles
            similar_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('type') == 'similar']
            interaction_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('type') == 'interaction']
            
            if similar_edges:
                nx.draw_networkx_edges(G, pos, edgelist=similar_edges, edge_color='blue', 
                                      style='dashed', alpha=0.6, width=2)
            if interaction_edges:
                nx.draw_networkx_edges(G, pos, edgelist=interaction_edges, edge_color='green', 
                                      alpha=0.8, width=2)
            
            # Enhanced title and legend
            plt.title(f'Gene Interaction Network for {gene_name}', fontsize=18, fontweight='bold', pad=20)
            
            # Create custom legend
            legend_elements = [
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=12, label='Query Gene'),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue', markersize=10, label='Similar Genes'),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgreen', markersize=10, label='Interaction Partners'),
                plt.Line2D([0], [0], color='blue', linestyle='--', linewidth=2, label='Similarity'),
                plt.Line2D([0], [0], color='green', linewidth=2, label='Predicted Interaction')
            ]
            plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
            
            plt.axis('off')
            plt.tight_layout()
            plt.show()
            
            # Print network statistics
            print(f"\nNetwork Statistics for {gene_name}:")
            print(f"  Total nodes: {G.number_of_nodes()}")
            print(f"  Total edges: {G.number_of_edges()}")
            print(f"  Similar genes: {len(similar_edges)}")
            print(f"  Predicted interactions: {len(interaction_edges)}")
            
        except ImportError:
            print("NetworkX and matplotlib required for visualization")
            print("Install with: pip install networkx matplotlib")
        except Exception as e:
            print(f"Visualization error: {e}")
    
    def visualize_pathway_network(self, data, gene_list, pathway_name="Pathway"):
        """Visualize interactions within a pathway"""
        try:
            # Get pathway interactions
            pathway_interactions = self.analyzer.find_pathway_interactions(data, gene_list, pathway_name)
            
            if not pathway_interactions:
                print(f"No interactions found within {pathway_name}")
                return
            
            # Create network
            G = nx.Graph()
            
            # Add all pathway genes as nodes
            available_genes = [gene for gene in gene_list if gene in self.analyzer.gene_list]
            for gene in available_genes:
                G.add_node(gene, color='lightblue', size=600)
            
            # Add top interactions as edges
            for interaction in pathway_interactions[:20]:  # Top 20 interactions
                G.add_edge(interaction['gene1'], interaction['gene2'], 
                          weight=interaction['interaction_score'])
            
            # Layout and plotting
            plt.figure(figsize=(16, 12))
            pos = nx.spring_layout(G, k=2, iterations=100, seed=42)
            
            # Node properties
            node_colors = [G.nodes[node].get('color', 'lightblue') for node in G.nodes()]
            node_sizes = [G.nodes[node].get('size', 600) for node in G.nodes()]
            
            # Edge properties
            edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
            edge_widths = [max(1, weight * 5) for weight in edge_weights]  # Scale edge width
            
            # Draw network
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, 
                                  alpha=0.8, edgecolors='black', linewidths=1)
            nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6, edge_color='green')
            nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
            
            plt.title(f'{pathway_name} Interaction Network', fontsize=18, fontweight='bold', pad=20)
            plt.axis('off')
            plt.tight_layout()
            plt.show()
            
            print(f"\n{pathway_name} Network Statistics:")
            print(f"  Nodes: {G.number_of_nodes()}")
            print(f"  Edges: {G.number_of_edges()}")
            print(f"  Average clustering: {nx.average_clustering(G):.3f}")
            
        except Exception as e:
            print(f"Pathway visualization error: {e}")
    
    def plot_interaction_scores_histogram(self, interactions, title="Interaction Scores Distribution"):
        """Plot histogram of interaction scores"""
        try:
            scores = [interaction['interaction_score'] for interaction in interactions]
            
            plt.figure(figsize=(10, 6))
            plt.hist(scores, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            plt.xlabel('Interaction Score')
            plt.ylabel('Frequency')
            plt.title(title)
            plt.grid(True, alpha=0.3)
            
            # Add statistics
            mean_score = np.mean(scores)
            median_score = np.median(scores)
            plt.axvline(mean_score, color='red', linestyle='--', label=f'Mean: {mean_score:.3f}')
            plt.axvline(median_score, color='orange', linestyle='--', label=f'Median: {median_score:.3f}')
            plt.legend()
            
            plt.tight_layout()
            plt.show()
            
            print(f"Score Statistics:")
            print(f"  Mean: {mean_score:.3f}")
            print(f"  Median: {median_score:.3f}")
            print(f"  Std: {np.std(scores):.3f}")
            print(f"  Range: {min(scores):.3f} to {max(scores):.3f}")
            
        except Exception as e:
            print(f"Histogram plotting error: {e}")
    
    def plot_gene_similarity_heatmap(self, data, gene_list, max_genes=20):
        """Plot similarity heatmap for a set of genes"""
        try:
            import seaborn as sns
            
            # Limit genes for readability
            genes_to_plot = gene_list[:max_genes]
            available_genes = [gene for gene in genes_to_plot if gene in self.analyzer.gene_list]
            
            if len(available_genes) < 2:
                print("Need at least 2 genes in dataset for heatmap")
                return
            
            # Get embeddings
            embeddings = self.analyzer.get_gene_embeddings(data)
            
            # Calculate similarity matrix
            similarity_matrix = np.zeros((len(available_genes), len(available_genes)))
            
            for i, gene1 in enumerate(available_genes):
                for j, gene2 in enumerate(available_genes):
                    if i == j:
                        similarity_matrix[i, j] = 1.0
                    else:
                        emb1, emb2 = embeddings[gene1], embeddings[gene2]
                        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                        similarity_matrix[i, j] = similarity
            
            # Plot heatmap
            plt.figure(figsize=(12, 10))
            sns.heatmap(similarity_matrix, 
                       xticklabels=available_genes, 
                       yticklabels=available_genes,
                       annot=True, 
                       cmap='coolwarm', 
                       center=0,
                       square=True)
            
            plt.title('Gene Similarity Heatmap (Cosine Similarity)', fontsize=16, pad=20)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("Seaborn required for heatmap visualization")
            print("Install with: pip install seaborn")
        except Exception as e:
            print(f"Heatmap plotting error: {e}")
    
    def create_summary_plots(self, data, interactions):
        """Create summary visualization plots"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Gene Interaction Analysis Summary', fontsize=18, fontweight='bold')
            
            # 1. Interaction scores histogram
            scores = [interaction['interaction_score'] for interaction in interactions]
            axes[0, 0].hist(scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 0].set_xlabel('Interaction Score')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].set_title('Distribution of Interaction Scores')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. Top genes by interaction count
            gene_counts = {}
            for interaction in interactions:
                gene_counts[interaction['gene1']] = gene_counts.get(interaction['gene1'], 0) + 1
                gene_counts[interaction['gene2']] = gene_counts.get(interaction['gene2'], 0) + 1
            
            top_genes = sorted(gene_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            genes, counts = zip(*top_genes)
            
            axes[0, 1].barh(genes, counts, color='lightgreen')
            axes[0, 1].set_xlabel('Number of Interactions')
            axes[0, 1].set_title('Top 10 Genes by Interaction Count')
            axes[0, 1].invert_yaxis()
            
            # 3. Confidence distribution
            confidences = [interaction['confidence'] for interaction in interactions]
            confidence_counts = {conf: confidences.count(conf) for conf in set(confidences)}
            
            axes[1, 0].pie(confidence_counts.values(), labels=confidence_counts.keys(), 
                          autopct='%1.1f%%', startangle=90)
            axes[1, 0].set_title('Interaction Confidence Distribution')
            
            # 4. Score vs rank plot
            sorted_scores = sorted(scores, reverse=True)
            ranks = range(1, len(sorted_scores) + 1)
            
            axes[1, 1].plot(ranks, sorted_scores, 'b-', alpha=0.7)
            axes[1, 1].set_xlabel('Interaction Rank')
            axes[1, 1].set_ylabel('Interaction Score')
            axes[1, 1].set_title('Interaction Scores by Rank')
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Summary plotting error: {e}")
