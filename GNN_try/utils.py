"""
Utility functions for file I/O and data management
"""

import os
import pickle
import pandas as pd
from datetime import datetime
from .config import Config


class ResultsSaver:
    """Handles saving and loading analysis results"""
    
    def __init__(self, output_dir="results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def save_results(self, analyzer, data, interactions, filename_prefix=None):
        """Save comprehensive analysis results"""
        filename_prefix = filename_prefix or Config.OUTPUT_PREFIX
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        try:
            # Save interactions
            interactions_df = pd.DataFrame(interactions)
            interactions_file = os.path.join(self.output_dir, f"{filename_prefix}_interactions_{timestamp}.csv")
            interactions_df.to_csv(interactions_file, index=False)
            print(f"Saved {len(interactions)} interactions to: {interactions_file}")
            
            # Save gene embeddings
            embeddings = analyzer.get_gene_embeddings(data)
            embeddings_df = pd.DataFrame(embeddings).T  # Transpose so genes are rows
            embeddings_file = os.path.join(self.output_dir, f"{filename_prefix}_embeddings_{timestamp}.csv")
            embeddings_df.to_csv(embeddings_file)
            print(f"Saved embeddings for {len(embeddings)} genes to: {embeddings_file}")
            
            # Save gene list
            gene_list_file = os.path.join(self.output_dir, f"{filename_prefix}_gene_list_{timestamp}.txt")
            with open(gene_list_file, 'w') as f:
                for gene in analyzer.gene_list:
                    f.write(f"{gene}\n")
            print(f"Saved gene list to: {gene_list_file}")
            
            # Save metadata
            metadata = {
                'timestamp': timestamp,
                'num_genes': len(analyzer.gene_list),
                'num_interactions': len(interactions),
                'top_interaction_score': max([i['interaction_score'] for i in interactions]) if interactions else 0,
                'config': {
                    'hidden_dim': Config.HIDDEN_DIM,
                    'num_layers': Config.NUM_LAYERS,
                    'epochs': Config.EPOCHS,
                    'learning_rate': Config.LEARNING_RATE,
                    'use_real_prior': Config.USE_REAL_PRIOR
                }
            }
            
            metadata_file = os.path.join(self.output_dir, f"{filename_prefix}_metadata_{timestamp}.json")
            import json
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Saved metadata to: {metadata_file}")
            
            return interactions_file, embeddings_file, gene_list_file, metadata_file
            
        except Exception as e:
            print(f"Error saving results: {e}")
            return None, None, None, None
    
    def load_results(self, timestamp):
        """Load previously saved results"""
        try:
            interactions_file = os.path.join(self.output_dir, f"gene_interaction_analysis_interactions_{timestamp}.csv")
            embeddings_file = os.path.join(self.output_dir, f"gene_interaction_analysis_embeddings_{timestamp}.csv")
            gene_list_file = os.path.join(self.output_dir, f"gene_interaction_analysis_gene_list_{timestamp}.txt")
            
            # Load interactions
            interactions_df = pd.read_csv(interactions_file)
            interactions = interactions_df.to_dict('records')
            
            # Load embeddings
            embeddings_df = pd.read_csv(embeddings_file, index_col=0)
            embeddings = embeddings_df.to_dict('index')
            
            # Load gene list
            with open(gene_list_file, 'r') as f:
                gene_list = [line.strip() for line in f.readlines()]
            
            print(f"Loaded results from {timestamp}")
            return interactions, embeddings, gene_list
            
        except Exception as e:
            print(f"Error loading results: {e}")
            return None, None, None
    
    def list_saved_results(self):
        """List all saved result timestamps"""
        try:
            files = os.listdir(self.output_dir)
            timestamps = set()
            
            for file in files:
                if 'interactions_' in file and file.endswith('.csv'):
                    timestamp = file.split('_')[-1].replace('.csv', '')
                    timestamps.add(timestamp)
            
            return sorted(list(timestamps), reverse=True)
            
        except Exception as e:
            print(f"Error listing results: {e}")
            return []


class ModelManager:
    """Handles saving and loading trained models"""
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
    
    def save_model(self, model, filename_prefix=None):
        """Save trained model"""
        filename_prefix = filename_prefix or "gene_interaction_gnn"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_file = os.path.join(self.models_dir, f"{filename_prefix}_model_{timestamp}.pth")
        
        try:
            import torch
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_config': {
                    'hidden_dim': model.hidden_dim,
                    'num_layers': model.num_layers,
                    'dropout': model.dropout
                },
                'timestamp': timestamp
            }, model_file)
            
            print(f"Saved model to: {model_file}")
            return model_file
            
        except Exception as e:
            print(f"Error saving model: {e}")
            return None
    
    def load_model(self, model_file, input_dim):
        """Load trained model"""
        try:
            import torch
            from .model import GeneInteractionGNN
            
            checkpoint = torch.load(model_file, map_location=Config.DEVICE)
            
            # Create model with saved config
            model_config = checkpoint['model_config']
            model = GeneInteractionGNN(
                input_dim=input_dim,
                hidden_dim=model_config['hidden_dim'],
                num_layers=model_config['num_layers'],
                dropout=model_config['dropout']
            )
            
            # Load state dict
            model.load_state_dict(checkpoint['model_state_dict'])
            
            print(f"Loaded model from: {model_file}")
            return model
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return None


class DataValidator:
    """Validates data quality and provides diagnostics"""
    
    @staticmethod

    def validate_config(config_dict):
        required_keys = ['db_path', 'n_samples', 'epochs', 'use_real_prior']
        missing = [key for key in required_keys if key not in config_dict]
        
        if missing:
            raise ValueError(f"Missing config keys: {missing}")
        else:
            print("✅ Config validation passed.")
        
    def validate_gene_data(df):
        """Validate gene data quality"""
        print("Validating gene data...")
        
        issues = []
        
        # Check for required columns
        required_cols = ['gene_id', 'score']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
        
        # Check for missing values
        if df['gene_id'].isna().any():
            issues.append("Missing gene IDs found")
        
        if df['score'].isna().any():
            issues.append(f"Missing scores: {df['score'].isna().sum()} rows")
        
        # Check data ranges
        if 'score' in df.columns:
            score_range = (df['score'].min(), df['score'].max())
            print(f"Score range: {score_range[0]:.3f} to {score_range[1]:.3f}")
            
            if abs(score_range[0]) > 100 or abs(score_range[1]) > 100:
                issues.append("Extreme score values detected - check data scaling")
        
        # Check gene distribution
        gene_counts = df['gene_id'].value_counts()
        print(f"Genes with data: {len(gene_counts)}")
        print(f"Average experiments per gene: {gene_counts.mean():.1f}")
        print(f"Genes with <{Config.MIN_EXPERIMENTS_PER_GENE} experiments: {(gene_counts < Config.MIN_EXPERIMENTS_PER_GENE).sum()}")
        
        # Report issues
        if issues:
            print("\nData Quality Issues:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("Data validation passed!")
        
        return len(issues) == 0
    
    @staticmethod
    def analyze_feature_distributions(df, feature_cols):
        """Analyze feature distributions"""
        print(f"\nAnalyzing {len(feature_cols)} features...")
        
        for feature in feature_cols:
            if feature in df.columns:
                if df[feature].dtype in ['int64', 'float64']:
                    print(f"{feature}: mean={df[feature].mean():.3f}, std={df[feature].std():.3f}")
                else:
                    unique_vals = df[feature].nunique()
                    print(f"{feature}: {unique_vals} unique values")
    
    @staticmethod
    def check_data_balance(df):
        """Check for data balance across experimental conditions"""
        print("\nChecking data balance...")
        
        # Check organism balance
        if 'Organism' in df.columns:
            organism_counts = df['Organism'].value_counts()
            print(f"Organism distribution: {organism_counts.to_dict()}")
        
        # Check cell line balance
        if 'Cell line' in df.columns:
            cell_line_counts = df['Cell line'].value_counts()
            print(f"Cell line distribution: {cell_line_counts.to_dict()}")
        
        # Check knockout balance
        if 'KO' in df.columns:
            ko_counts = df['KO'].value_counts()
            print(f"Knockout distribution: {ko_counts.to_dict()}")


class ConfigManager:
    """Manages configuration updates and validation"""
    
    @staticmethod
    def update_config_from_data(df):
        """Update configuration based on data characteristics"""
        num_samples = len(df)
        num_genes = df['gene_id'].nunique()
        
        # Suggest sample size
        if num_samples > 100000:
            suggested_samples = min(100000, num_samples)
            print(f"Large dataset detected. Consider using n_samples={suggested_samples}")
        
        # Suggest minimum experiments
        gene_counts = df['gene_id'].value_counts()
        median_experiments = gene_counts.median()
        
        if median_experiments < Config.MIN_EXPERIMENTS_PER_GENE:
            suggested_min = max(5, int(median_experiments * 0.5))
            print(f"Low experiment counts. Consider reducing min_experiments to {suggested_min}")
        
        # Suggest epochs based on dataset size
        if num_genes < 1000:
            suggested_epochs = 300
        elif num_genes < 5000:
            suggested_epochs = 200
        else:
            suggested_epochs = 150
        
        print(f"Suggested epochs: {suggested_epochs} (based on {num_genes} genes)")
    
    @staticmethod
    def validate_config():
        """Validate current configuration"""
        print("Validating configuration...")
        
        # Check device availability
        import torch
        if Config.DEVICE == 'cuda' and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available, falling back to CPU")
            Config.DEVICE = 'cpu'
        
        # Check parameter ranges
        if Config.LEARNING_RATE > 0.1:
            print("Warning: Learning rate might be too high")
        
        if Config.DROPOUT > 0.5:
            print("Warning: Dropout rate might be too high")
        
        print(f"Configuration validated. Using device: {Config.DEVICE}")


def format_time(seconds):
    """Format seconds into human readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def print_progress_bar(iteration, total, prefix='', suffix='', length=50):
    """Print a progress bar"""
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='', flush=True)
    
    if iteration == total:
        print()  
