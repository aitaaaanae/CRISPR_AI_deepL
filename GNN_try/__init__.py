"""
Gene Interaction GNN Package

A comprehensive toolkit for discovering gene interactions from CRISPR screening data
using Graph Neural Networks with prior biological knowledge integration.
"""

__version__ = "1.0.0"
__author__ = "Gene Interaction Analysis Team"

# Import main classes and functions
from .config import Config
from .data import GeneInteractionDataProcessor
from .prior_knowledge import PriorKnowledgeLoader
from .model import GeneInteractionGNN, ModelTrainer
from .analysis import GeneAnalyzer
from .visualization import NetworkVisualizer
from .utils import ResultsSaver, ModelManager, DataValidator, ConfigManager
from .main import (
    GeneInteractionPipeline,
    run_gene_interaction_analysis,
    analyze_your_gene,
    analyze_gene_list
)

# Package-level convenience functions
def quick_analysis(db_path, gene_of_interest, n_samples=50000, epochs=150):
    """
    Quick analysis of a single gene of interest
    
    Args:
        db_path: Path to database
        gene_of_interest: Gene symbol to analyze
        n_samples: Number of samples to use
        epochs: Training epochs
    
    Returns:
        Analysis results for the gene
    """
    pipeline, interactions = run_gene_interaction_analysis(
        db_path=db_path,
        n_samples=n_samples,
        epochs=epochs,
        save_results=False
    )
    
    return analyze_your_gene(pipeline, gene_of_interest)


def pathway_analysis(db_path, gene_list, pathway_name="Custom Pathway", 
                    n_samples=50000, epochs=150):
    """
    Quick pathway analysis
    
    Args:
        db_path: Path to database
        gene_list: List of genes in pathway
        pathway_name: Name of the pathway
        n_samples: Number of samples to use
        epochs: Training epochs
    
    Returns:
        Pathway interaction results
    """
    pipeline, interactions = run_gene_interaction_analysis(
        db_path=db_path,
        n_samples=n_samples,
        epochs=epochs,
        save_results=False
    )
    
    return analyze_gene_list(pipeline, gene_list, pathway_name)


# Default configuration update function
def configure(database_path=None, device=None, epochs=None, learning_rate=None, 
              use_real_prior=None, output_dir=None):
    """
    Update package configuration
    
    Args:
        database_path: Path to your database.db file
        device: 'cpu' or 'cuda'
        epochs: Number of training epochs
        learning_rate: Learning rate for training
        use_real_prior: Whether to use real STRING database
        output_dir: Directory for saving results
    """
    if database_path:
        Config.update_database_path(database_path)
    if device:
        Config.set_device(device)
    if epochs:
        Config.EPOCHS = epochs
    if learning_rate:
        Config.LEARNING_RATE = learning_rate
    if use_real_prior is not None:
        Config.USE_REAL_PRIOR = use_real_prior
    if output_dir:
        Config.OUTPUT_PREFIX = output_dir


# Print package info
def info():
    """Print package information"""
    print(f"Gene Interaction GNN v{__version__}")
    print(f"Author: {__author__}")
    print()
    print("🧬 Features:")
    print("  • CRISPR screening data analysis")
    print("  • Graph Neural Networks for interaction prediction")
    print("  • STRING database integration")
    print("  • Rich metadata feature engineering")
    print("  • Interactive network visualizations")
    print("  • Batch gene and pathway analysis")
    print()
    print("📚 Quick Start:")
    print("  import gene_interaction_gnn as gnn")
    print("  gnn.configure(database_path='path/to/database.db')")
    print("  results = gnn.quick_analysis(db_path, 'TP53')")
    print()
    print("📖 Documentation: See README.md for detailed usage")


# Print current configuration
def show_config():
    """Show current configuration"""
    print("Current Configuration:")
    print("=" * 50)
    print(f"Database Path: {Config.DATABASE_PATH}")
    print(f"Device: {Config.DEVICE}")
    print(f"Samples: {Config.N_SAMPLES:,}")
    print(f"Min Experiments/Gene: {Config.MIN_EXPERIMENTS_PER_GENE}")
    print(f"Epochs: {Config.EPOCHS}")
    print(f"Learning Rate: {Config.LEARNING_RATE}")
    print(f"Hidden Dimensions: {Config.HIDDEN_DIM}")
    print(f"Dropout: {Config.DROPOUT}")
    print(f"Use Real Prior Knowledge: {Config.USE_REAL_PRIOR}")
    print(f"STRING Confidence: {Config.STRING_MIN_CONFIDENCE}")
    print(f"Organism Filter: {Config.ORGANISM_FILTER}")


# Version check and dependencies
def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        ('torch', 'PyTorch'),
        ('torch_geometric', 'PyTorch Geometric'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('sklearn', 'Scikit-learn'),
        ('networkx', 'NetworkX'),
        ('matplotlib', 'Matplotlib'),
        ('requests', 'Requests')
    ]
    
    missing_packages = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False
    else:
        print("\n🎉 All dependencies are installed!")
        return True


# Create example usage documentation
def examples():
    """Show usage examples"""
    print("Gene Interaction GNN - Usage Examples")
    print("=" * 50)
    
    print("\n1. Quick Gene Analysis:")
    print("   import gene_interaction_gnn as gnn")
    print("   results = gnn.quick_analysis('database.db', 'TP53')")
    print("")
    
    print("2. Pathway Analysis:")
    print("   dna_genes = ['TP53', 'BRCA1', 'ATM', 'PARP1']")
    print("   results = gnn.pathway_analysis('database.db', dna_genes, 'DNA Repair')")
    print("")
    
    print("3. Full Pipeline:")
    print("   pipeline = gnn.GeneInteractionPipeline('database.db')")
    print("   interactions = pipeline.run_full_analysis(epochs=200)")
    print("   pipeline.analyze_gene('TP53', visualize=True)")
    print("")
    
    print("4. Configuration:")
    print("   gnn.configure(")
    print("       database_path='path/to/database.db',")
    print("       device='cuda',")
    print("       epochs=200,")
    print("       use_real_prior=True")
    print("   )")
    print("")
    
    print("5. Batch Analysis:")
    print("   genes = ['TP53', 'BRCA1', 'ATM', 'PARP1', 'XRCC1']")
    print("   pipeline = gnn.GeneInteractionPipeline('database.db')")
    print("   pipeline.run_full_analysis()")
    print("   results = pipeline.batch_analyze_genes(genes)")
    print("")
    
    print("6. Check System:")
    print("   gnn.check_dependencies()  # Check if all packages installed")
    print("   gnn.show_config()         # Show current settings")
    print("   gnn.info()                # Package information")


# Helper function for Jupyter notebook users
def setup_notebook():
    """Setup for Jupyter notebook usage"""
    print("Setting up Gene Interaction GNN for Jupyter...")
    
    # Check dependencies
    deps_ok = check_dependencies()
    
    if not deps_ok:
        print("\n❌ Please install missing dependencies first!")
        return False
    
    # Show current config
    print("\n" + "=" * 50)
    show_config()
    
    print("\n" + "=" * 50)
    print("✅ Setup complete! Ready to use.")
    print("\nNext steps:")
    print("1. Configure your database: gnn.configure(database_path='your/path')")
    print("2. Run analysis: results = gnn.quick_analysis(db_path, 'TP53')")
    print("3. Or see examples: gnn.examples()")
    
    return True


# Quick start function
def quickstart(db_path, demo_gene="TP53"):
    """
    Quick demonstration of the package
    
    Args:
        db_path: Path to your database
        demo_gene: Gene to demonstrate with
    """
    print(f"Gene Interaction GNN - Quick Start Demo")
    print("=" * 50)
    print(f"Database: {db_path}")
    print(f"Demo gene: {demo_gene}")
    print()
    
    try:
        # Configure
        configure(database_path=db_path)
        
        # Run quick analysis
        print("Running quick analysis...")
        results = quick_analysis(db_path, demo_gene, n_samples=10000, epochs=50)
        
        if results:
            print(f"✅ Success! Found {results['num_similar']} similar genes")
            print(f"   and {results['num_interactions']} predicted interactions for {demo_gene}")
            
            print(f"\nTop 3 similar genes to {demo_gene}:")
            for i, (gene, sim) in enumerate(results['similar_genes'][:3], 1):
                print(f"  {i}. {gene} (similarity: {sim:.3f})")
        else:
            print(f"❌ Gene {demo_gene} not found in dataset")
        
        return results
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("Make sure your database path is correct and dependencies are installed")
        return None


# Export main functions for easy access
__all__ = [
    # Main classes
    'Config',
    'GeneInteractionDataProcessor',
    'PriorKnowledgeLoader', 
    'GeneInteractionGNN',
    'ModelTrainer',
    'GeneAnalyzer',
    'NetworkVisualizer',
    'ResultsSaver',
    'ModelManager',
    'DataValidator',
    'ConfigManager',
    'GeneInteractionPipeline',
    
    # Main functions
    'run_gene_interaction_analysis',
    'analyze_your_gene',
    'analyze_gene_list',
    
    # Convenience functions
    'quick_analysis',
    'pathway_analysis',
    'configure',
    'info',
    'show_config',
    'check_dependencies',
    'examples',
    'setup_notebook',
    'quickstart'
]

# Welcome message when package is imported
print(f"Gene Interaction GNN v{__version__} loaded!")
print("Type gnn.info() for package information or gnn.examples() for usage examples.")
