"""
Data processing module for CRISPR screening data
"""

import pandas as pd
import numpy as np
import sqlite3
import requests
import time
from sklearn.preprocessing import StandardScaler, LabelEncoder
from .config import Config


class GeneInteractionDataProcessor:
    """
    Enhanced processor for CRISPR screening data with rich metadata integration
    """
    
    def __init__(self, organism_filter=None):
        """Initialize the data processor"""
        self.organism_filter = organism_filter or Config.ORGANISM_FILTER
        self.gene_encoder = LabelEncoder()
        self.experiment_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.gene_to_idx = {}
        self.experiment_features = {}
        self.encoders = {}
        
    def filter_organism(self, df, organism_column='Organism'):
        """Filter to keep only specified organism"""
        if organism_column not in df.columns:
            print(f"Warning: {organism_column} column not found, skipping organism filtering")
            return df
            
        if self.organism_filter:
            mask = df[organism_column] == self.organism_filter
            filtered_df = df[mask].copy()
            print(f"Filtered to {self.organism_filter}: kept {len(filtered_df)} rows, removed {len(df) - len(filtered_df)}")
            return filtered_df
        else:
            return df
    
    def load_data_diverse(self, db_path, limit=None):
        """Load diverse sample from database"""
        limit = limit or Config.N_SAMPLES
        print("Loading diverse data from database...")
        
        conn = sqlite3.connect(db_path)
        
        # Load metadata
        base_path = db_path.replace('/database.db', '')
        df_comparisons = pd.read_csv(f"{base_path}/comparisons_metadata.csv.gz")
        df_experiments = pd.read_csv(f"{base_path}/experiments_metadata.csv.gz")
        
        print(f"Found {len(df_comparisons)} comparisons, {len(df_experiments)} experiments")
        
        # Sample diverse comparisons
        if len(df_comparisons) > 300:
            sampled_comparisons = df_comparisons.sample(n=300, random_state=42)
        else:
            sampled_comparisons = df_comparisons
        
        comparison_ids = sampled_comparisons['Comparison ID'].tolist()
        comparison_ids_str = ','.join([f"'{cid}'" for cid in comparison_ids])
        
        # Load stat data
        query = f"""
        SELECT * FROM stat 
        WHERE comparison_id IN ({comparison_ids_str})
        LIMIT {limit}
        """
        
        df_stat = pd.read_sql_query(query, conn)
        conn.close()
        
        # Merge with metadata
        df_full = df_stat.merge(df_comparisons, left_on="comparison_id", right_on="Comparison ID", how="left")
        df_full = df_full.merge(df_experiments, left_on="experiment_id", right_on="Experiment ID", how="left")
        
        print(f"Loaded {len(df_full)} rows with {df_full['gene_id'].nunique()} unique genes")
        return df_full
    
    def preprocess_data(self, df):
        """Enhanced preprocessing adapted to actual data structure"""
        print("Preprocessing data with enhanced features...")
        
        # Keep only rows with essential data
        df = df.dropna(subset=['gene_id', 'score']).copy()
        
        # Core numerical features 
        core_features = [col for col in Config.CORE_FEATURES if col in df.columns]
        
        # Categorical features
        categorical_features = []
        for col_name, col_key in Config.CATEGORICAL_MAPPINGS:
            if col_key in df.columns and df[col_key].nunique() > 1:
                df[col_key] = df[col_key].fillna('Unknown')
                self.encoders[col_name] = LabelEncoder()
                df[f'{col_name}_encoded'] = self.encoders[col_name].fit_transform(df[col_key])
                categorical_features.append(f'{col_name}_encoded')
                print(f"  Encoded {col_key}: {df[col_key].nunique()} categories -> {df[col_key].unique()[:3].tolist()}")
        
        # Numerical features
        numerical_features = []
        for col_name, col_key in Config.NUMERICAL_MAPPINGS:
            if col_key in df.columns:
                df[col_key] = pd.to_numeric(df[col_key], errors='coerce')
                if not df[col_key].isna().all():
                    df[f'{col_name}_norm'] = df[col_key].fillna(df[col_key].median())
                    numerical_features.append(f'{col_name}_norm')
                    print(f"  Added numerical feature {col_key}: range {df[col_key].min():.2f} to {df[col_key].max():.2f}")
        
        # Interaction features
        interaction_features = self._create_interaction_features(df, categorical_features)
        
        # Final feature list
        feature_cols = core_features + categorical_features + numerical_features + interaction_features
        
        print(f"\nEnhanced Features ({len(feature_cols)}):")
        print(f"  Core: {core_features}")
        print(f"  Categorical: {categorical_features}")
        print(f"  Numerical: {numerical_features}")
        print(f"  Interaction: {interaction_features}")
        print(f"Final data: {len(df)} rows, {df['gene_id'].nunique()} genes")
        
        return df, feature_cols
    
    def _create_interaction_features(self, df, categorical_features):
        """Create interaction features"""
        interaction_features = []
        
        # KO x Cell line interactions
        if 'ko_encoded' in categorical_features and 'cell_line_encoded' in categorical_features:
            df['ko_cellline_interaction'] = (
                df['ko_encoded'].astype(str) + '_' + 
                df['cell_line_encoded'].astype(str)
            )
            interaction_le = LabelEncoder()
            df['ko_cellline_encoded'] = interaction_le.fit_transform(df['ko_cellline_interaction'])
            interaction_features.append('ko_cellline_encoded')
            self.encoders['ko_cellline'] = interaction_le
            print(f"  Created KO x cell line interactions: {df['ko_cellline_interaction'].nunique()} combinations")
        
        # Timepoint x KO interactions
        if 'timepoint_encoded' in categorical_features and 'ko_encoded' in categorical_features:
            df['timepoint_ko_interaction'] = (
                df['timepoint_encoded'].astype(str) + '_' + 
                df['ko_encoded'].astype(str)
            )
            time_ko_le = LabelEncoder()
            df['timepoint_ko_encoded'] = time_ko_le.fit_transform(df['timepoint_ko_interaction'])
            interaction_features.append('timepoint_ko_encoded')
            self.encoders['timepoint_ko'] = time_ko_le
            print(f"  Created timepoint x KO interactions: {df['timepoint_ko_interaction'].nunique()} combinations")
        
        # Contrast diversity
        if 'contrast_encoded' in categorical_features:
            contrast_diversity = df.groupby('gene_id')['contrast_encoded'].nunique().to_dict()
            df['contrast_diversity'] = df['gene_id'].map(contrast_diversity)
            interaction_features.append('contrast_diversity')
            print(f"  Added contrast diversity: genes appear in 1-{df['contrast_diversity'].max()} contrasts")
        
        return interaction_features
    
    def create_gene_embeddings(self, df, feature_cols, min_experiments=None):
        """Create enhanced gene feature vectors"""
        min_experiments = min_experiments or Config.MIN_EXPERIMENTS_PER_GENE
        print("Creating enhanced gene embeddings...")
        
        gene_features = {}
        genes = []
        
        # Separate feature types
        core_features = [col for col in feature_cols if col in Config.CORE_FEATURES]
        categorical_features = [col for col in feature_cols if '_encoded' in col and '_norm' not in col and col != 'contrast_diversity']
        numerical_features = [col for col in feature_cols if '_norm' in col or col == 'contrast_diversity']
        
        print(f"  Core: {len(core_features)}, Categorical: {len(categorical_features)}, Numerical: {len(numerical_features)}")
        
        for gene in df['gene_id'].unique():
            gene_data = df[df['gene_id'] == gene]
            
            if len(gene_data) < min_experiments:
                continue
            
            feature_components = []
            
            # Core statistical features
            if core_features:
                core_data = gene_data[core_features]
                feature_components.extend([
                    core_data.mean().values,
                    core_data.std().fillna(0).values,
                    core_data.min().values,
                    core_data.max().values,
                    core_data.median().values
                ])
            
            # Categorical features
            if categorical_features:
                for cat_col in categorical_features:
                    mode_val = gene_data[cat_col].mode()
                    mode_val = mode_val.iloc[0] if len(mode_val) > 0 else 0
                    feature_components.append([mode_val])
                    
                    diversity = gene_data[cat_col].nunique()
                    feature_components.append([diversity])
            
            # Numerical features
            if numerical_features:
                num_data = gene_data[numerical_features]
                feature_components.extend([
                    num_data.mean().fillna(0).values,
                    num_data.std().fillna(0).values
                ])
            
            # Context features
            context_features = [
                len(gene_data),
                gene_data['comparison_id'].nunique(),
                gene_data['experiment_id'].nunique() if 'experiment_id' in gene_data.columns else 0,
            ]
            feature_components.append(context_features)
            
            # Score percentiles
            if 'score' in gene_data.columns:
                score_percentiles = np.percentile(gene_data['score'], [10, 25, 50, 75, 90])
                feature_components.append(score_percentiles)
            
            # Concatenate all components
            feature_vector = np.concatenate([np.array(comp).flatten() for comp in feature_components])
            
            gene_features[gene] = feature_vector
            genes.append(gene)
        
        # Standardize
        X = np.array([gene_features[gene] for gene in genes])
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Created embeddings for {len(genes)} genes, {X_scaled.shape[1]} features")
        return X_scaled, genes
