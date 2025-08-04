"""
Configuration settings for the Gene Interaction GNN
"""

import torch

class Config:
    """Configuration class for all settings"""
    
    # Database settings
    DATABASE_PATH = "/path/to/your/database.db"
    N_SAMPLES = 50000
    MIN_EXPERIMENTS_PER_GENE = 20
    
    # Model settings
    HIDDEN_DIM = 128
    NUM_LAYERS = 3
    DROPOUT = 0.2
    LEARNING_RATE = 0.01
    EPOCHS = 200
    
    # Prior knowledge settings
    USE_REAL_PRIOR = True
    STRING_MIN_CONFIDENCE = 0.4
    STRING_API_URL = "https://version-11-5.string-db.org/api"
    STRING_SPECIES = 9606  # Human
    STRING_TIMEOUT = 60
    
    # Device settings
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Organism filtering
    ORGANISM_FILTER = 'Human'
    
    # Analysis settings
    TOP_INTERACTIONS = 100
    TOP_SIMILAR_GENES = 20
    BATCH_SIZE = 10000
    
    # Visualization settings
    FIGURE_SIZE = (15, 10)
    NETWORK_LAYOUT_SEED = 42
    
    # File output settings
    OUTPUT_PREFIX = "gene_interaction_analysis"
    SAVE_RESULTS = True
    
    # Feature engineering settings
    CATEGORICAL_MAPPINGS = [
        ('cell_line', 'Cell line'),
        ('ko', 'KO'),
        ('contrast', 'Contrast'),
        ('timepoint', 'Timepoint'),
        ('control_ko', 'ControlKO'),
        ('treatment', 'Treatment'),
        ('source', 'Source'),
        ('control_treatment', 'ControlTreatment'),
        ('control_cell_line', 'ControlCell line'),
    ]
    
    NUMERICAL_MAPPINGS = [
        ('dose', 'Dose'),
        ('growth_inhibition', 'Growth inhibition %'),
        ('days_grown', 'Days grown'),
        ('control_dose', 'ControlDose'),
        ('control_growth_inhibition', 'ControlGrowth inhibition %'),
        ('control_days_grown', 'ControlDays grown'),
    ]
    
    CORE_FEATURES = ['score', 'fdr', 'pos_p', 'neg_p']
    
    @classmethod
    def update_database_path(cls, path):
        """Update database path"""
        cls.DATABASE_PATH = path
    
    @classmethod
    def set_device(cls, device):
        """Set computing device"""
        cls.DEVICE = device
    
    @classmethod
    def get_string_params(cls):
        """Get STRING API parameters"""
        return {
            "species": cls.STRING_SPECIES,
            "required_score": int(cls.STRING_MIN_CONFIDENCE * 1000),
            "network_type": "functional",
            "caller_identity": "gene_interaction_gnn"
        }

    # Add this at the end of config.py

def get_config():
    """Return a dictionary version of the Config class."""
    return {
        "db_path": Config.DATABASE_PATH,
        "n_samples": Config.N_SAMPLES,
        "epochs": Config.EPOCHS,
        "use_real_prior": Config.USE_REAL_PRIOR,
        "save_results": Config.SAVE_RESULTS,
        "top_interactions": Config.TOP_INTERACTIONS,
        "device": Config.DEVICE
    }
    
