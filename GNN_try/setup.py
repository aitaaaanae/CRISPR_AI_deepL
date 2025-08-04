from setuptools import setup, find_packages

setup(
    name="gene_interaction_gnn",
    version="1.0.0",
    packages=["gene_interaction_gnn"],
    package_dir={"gene_interaction_gnn": "."},
    install_requires=[
        "torch>=1.9.0",
        "torch-geometric>=2.0.0", 
        "pandas>=1.3.0",
        "numpy>=1.20.0",
        "scikit-learn>=1.0.0",
        "networkx>=2.6.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "requests>=2.25.0"
    ],
    author="Gene Interaction Analysis Team",
    description="Gene interaction discovery using Graph Neural Networks",
    long_description="A comprehensive toolkit for discovering gene interactions from CRISPR screening data using Graph Neural Networks with prior biological knowledge integration.",
    python_requires=">=3.7",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)
