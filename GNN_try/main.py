"""
Main pipeline for gene interaction analysis
"""

import torch
from torch_geometric.data import Data
import time

from .config import Config
from .data import GeneInteractionDataProcessor
from .prior_knowledge import PriorKnowledgeLoader
from .model import GeneInteractionGNN, ModelTrainer
from .analysis import GeneAnalyzer
from .visualization import NetworkVisualizer
from .utils import ResultsSaver, ModelManager, DataValidator, ConfigManager, format_time


class GeneInteractionPipeline:
    """Main pipeline for gene interaction analysis"""
    
    def __init__(self, db_path=None, config=None):
        self.db_path = db_path or Config.DATABASE_PATH
        self.device = Config.DEVICE
        
        # Initialize components
        self.processor = GeneInteractionDataProcessor()
        self.prior_loader = PriorKnowledgeLoader()
        self.model = None
        self.trainer = None
        self.analyzer = None
        self.visualizer = None
        self.data = None
        
        # Results storage
        self.gene_list = None
        self.gene_to_idx = {}
        self.results_saver = ResultsSaver()
        self.model_manager = ModelManager()
        
        print(f"Initialized Gene Interaction Pipeline")
        print(f"Database: {self.db_path}")
        print(f"Device: {self.device}")
    
    def run_full_analysis(self, n_samples=None, epochs=None, use_real_prior=None, 
                         save_results=None, model_name=None):
        """Run the complete gene interaction analysis pipeline"""
        
        start_time = time.time()
        print("=" * 70)
        print("GENE INTERACTION ANALYSIS PIPELINE")
        print("=" * 70)
        from config import get_config
        config = get_config()
        DataValidator.validate_config(config)
        
        # Set parameters
        n_samples = n_samples or Config.N_SAMPLES
        epochs = epochs or Config.EPOCHS
        use_real_prior = use_real_prior if use_real_prior is not None else Config.USE_REAL_PRIOR
        save_results = save_results if save_results is not None else Config.SAVE_RESULTS
        
        try:
            # Step 1: Load and preprocess data
            print("\n🔄 Step 1: Loading and preprocessing data...")
            step_start = time.time()
            
            self.data = self.prepare_data(n_samples, use_real_prior)
            
            step_time = time.time() - step_start
            print(f"✅ Data preparation completed in {format_time(step_time)}")
            
            # Step 2: Train model
            print(f"\n�� Step 2: Training GNN model ({epochs} epochs)...")
            step_start = time.time()
            
            self.train_model(epochs)
            
            step_time = time.time() - step_start
            print(f"✅ Model training completed in {format_time(step_time)}")
            
            # Step 3: Generate predictions
            print(f"\n🔄 Step 3: Generating interaction predictions...")
            step_start = time.time()
            
            interactions = self.predict_interactions(top_k=Config.TOP_INTERACTIONS)
            
            step_time = time.time() - step_start
            print(f"✅ Predictions generated in {format_time(step_time)}")
            
            # Step 4: Save results
            if save_results:
                print(f"\n🔄 Step 4: Saving results...")
                step_start = time.time()
                
                self.save_analysis_results(interactions, model_name)
                
                step_time = time.time() - step_start
                print(f"✅ Results saved in {format_time(step_time)}")
            
            # Summary
            total_time = time.time() - start_time
            print("\n" + "=" * 70)
            print("ANALYSIS COMPLETE!")
            print("=" * 70)
            print(f"📊 Genes analyzed: {len(self.gene_list):,}")
            print(f"🔗 Top interactions found: {len(interactions)}")
            print(f"⏱️  Total time: {format_time(total_time)}")
            print(f"💾 Results {'saved' if save_results else 'not saved'}")
            
            return interactions
            
        except Exception as e:
            print(f"\n❌ Pipeline failed: {e}")
            raise e
    
    def prepare_data(self, n_samples, use_real_prior, config):
        """Prepare data for training"""
        
        # Load and validate data
        DataValidator.validate_config(config)
        df = self.processor.load_data_diverse(self.db_path, limit=n_samples)
        # self.data = self.prepare_data(config, n_samples, use_real_prior)
        # Validate data quality
        DataValidator.validate_config(config)
        if not DataValidator.validate_gene_data(df):
            print("⚠️  Data quality issues detected, but continuing...")
        
        # Filter and preprocess
        df_filtered = self.processor.filter_organism(df)
        df_processed, feature_cols = self.processor.preprocess_data(df_filtered)
        
        # Analyze features
        DataValidator.analyze_feature_distributions(df_processed, feature_cols)
        DataValidator.check_data_balance(df_processed)
        
        # Create gene embeddings
        gene_embeddings, gene_list = self.processor.create_gene_embeddings(
            df_processed, feature_cols, Config.MIN_EXPERIMENTS_PER_GENE
        )
        
        # Store gene information
        self.gene_list = gene_list
        self.gene_to_idx = {gene: idx for idx, gene in enumerate(gene_list)}
        
        # Load prior knowledge
        edge_index, edge_weights = self.prior_loader.load_prior_knowledge(
            gene_list, use_real_data=use_real_prior
        )
        
        # Create PyTorch Geometric data
        gene_features_tensor = torch.FloatTensor(gene_embeddings).to(self.device)
        edge_index_tensor = torch.LongTensor(edge_index).to(self.device)
        edge_weights_tensor = torch.FloatTensor(edge_weights).to(self.device) if len(edge_weights) > 0 else None
        
        data = Data(
            x=gene_features_tensor,
            edge_index=edge_index_tensor,
            edge_attr=edge_weights_tensor
        )
        
        print(f"📈 Prepared data: {len(gene_list)} genes, {gene_features_tensor.shape[1]} features")
        print(f"🔗 Prior knowledge: {len(edge_weights) if len(edge_weights) > 0 else 0} edges")
        
        return data
    
    def train_model(self, epochs):
        """Train the GNN model"""
        
        # Initialize model
        input_dim = self.data.x.shape[1]
        self.model = GeneInteractionGNN(input_dim).to(self.device)
        self.trainer = ModelTrainer(self.model, self.device)
        
        print(f"🏗️  Model architecture:")
        print(f"   Input dim: {input_dim}")
        print(f"   Hidden dim: {Config.HIDDEN_DIM}")
        print(f"   Layers: {Config.NUM_LAYERS}")
        print(f"   Dropout: {Config.DROPOUT}")
        
        # Train model
        self.model = self.trainer.train_model(self.data, epochs=epochs)
        
        # Initialize analyzer and visualizer
        self.analyzer = GeneAnalyzer(self.model, self.gene_list, self.gene_to_idx, self.device)
        self.visualizer = NetworkVisualizer(self.analyzer)
    
    def predict_interactions(self, top_k=None):
        """Generate interaction predictions"""
        if not self.analyzer:
            raise ValueError("Model must be trained before making predictions")
        
        top_k = top_k or Config.TOP_INTERACTIONS
        interactions = self.analyzer.predict_interactions(self.data, top_k=top_k)
        
        print(f"\n🔝 Top {min(10, len(interactions))} predicted interactions:")
        for i, interaction in enumerate(interactions[:10], 1):
            print(f"{i:2d}. {interaction['gene1']} ↔ {interaction['gene2']}: "
                  f"Score = {interaction['interaction_score']:.3f} "
                  f"({interaction['confidence']})")
        
        return interactions
    
    def analyze_gene(self, gene_name, top_k=None, visualize=True):
        """Analyze a specific gene"""
        if not self.analyzer:
            raise ValueError("Model must be trained before analysis")
        
        top_k = top_k or Config.TOP_SIMILAR_GENES
        
        print(f"\n🧬 Analyzing gene: {gene_name}")
        analysis = self.analyzer.analyze_gene(self.data, gene_name, top_k)
        
        if analysis and visualize:
            print(f"\n📊 Creating network visualization...")
            self.visualizer.visualize_gene_network(self.data, gene_name, top_k=10)
        
        return analysis
    
    def batch_analyze_genes(self, gene_list, top_k=15):
        """Analyze multiple genes"""
        if not self.analyzer:
            raise ValueError("Model must be trained before analysis")
        
        print(f"\n🔬 Batch analyzing {len(gene_list)} genes...")
        return self.analyzer.batch_analyze_genes(self.data, gene_list, top_k)
    
    def analyze_pathway(self, gene_list, pathway_name="Custom Pathway", visualize=True):
        """Analyze interactions within a pathway"""
        if not self.analyzer:
            raise ValueError("Model must be trained before analysis")
        
        print(f"\n🛤️  Analyzing pathway: {pathway_name}")
        interactions = self.analyzer.find_pathway_interactions(self.data, gene_list, pathway_name)
        
        if interactions and visualize:
            print(f"\n📊 Creating pathway network visualization...")
            self.visualizer.visualize_pathway_network(self.data, gene_list, pathway_name)
        
        return interactions
    
    def create_summary_visualizations(self, interactions):
        """Create summary visualization plots"""
        if not self.visualizer:
            raise ValueError("Model must be trained before visualization")
        
        print(f"\n📈 Creating summary visualizations...")
        self.visualizer.create_summary_plots(self.data, interactions)
    
    def save_analysis_results(self, interactions, model_name=None):
        """Save all analysis results"""
        if not self.analyzer:
            raise ValueError("No analysis results to save")
        
        # Save results
        files = self.results_saver.save_results(self.analyzer, self.data, interactions)
        
        # Save model
        if model_name:
            model_file = self.model_manager.save_model(self.model, model_name)
        
        return files
    
    def load_previous_results(self, timestamp):
        """Load previously saved results"""
        return self.results_saver.load_results(timestamp)
    
    def list_available_results(self):
        """List all available saved results"""
        return self.results_saver.list_saved_results()


# High-level convenience functions
def run_gene_interaction_analysis(db_path, n_samples=50000, epochs=200, 
                                 use_real_prior=True, save_results=True):
    """
    Convenience function to run complete analysis
    """
    # Update config
    Config.update_database_path(db_path)
    
    # Run pipeline
    pipeline = GeneInteractionPipeline(db_path)
    interactions = pipeline.run_full_analysis(
        n_samples=n_samples,
        epochs=epochs,
        use_real_prior=use_real_prior,
        save_results=save_results
    )
    
    return pipeline, interactions


def analyze_your_gene(pipeline, gene_name, top_k=20, visualize=True):
    """
    Convenience function to analyze a specific gene
    """
    return pipeline.analyze_gene(gene_name, top_k, visualize)


def analyze_gene_list(pipeline, gene_list, pathway_name="Gene Set", visualize=True):
    """
    Convenience function to analyze a list of genes
    """
    return pipeline.analyze_pathway(gene_list, pathway_name, visualize)


# Example usage
if __name__ == "__main__":
    # Example configuration
    db_path = "/path/to/your/database.db"
    
    print("Gene Interaction Analysis Pipeline")
    print("Update the database path above and run!")
    
    # Example run:
    # pipeline, interactions = run_gene_interaction_analysis(
    #     db_path=db_path,
    #     n_samples=50000,
    #     epochs=150,
    #     use_real_prior=True
    # )
    # 
    # # Analyze specific genes
    # analyze_your_gene(pipeline, "TP53", visualize=True)
    # analyze_your_gene(pipeline, "BRCA1", visualize=True)
    # 
    # # Analyze a pathway
    # dna_repair_genes = ["TP53", "BRCA1", "ATM", "PARP1", "XRCC1"]
    # analyze_gene_list(pipeline, dna_repair_genes, "DNA Repair Pathway")
