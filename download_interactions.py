#!/usr/bin/env python3
"""
Download Biological Interactions Programmatically
Fetches protein-protein interactions from public databases
"""

import pandas as pd
import requests
import gzip
import io
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def download_string_interactions(species=9606, score_threshold=400, output_file="string_interactions.tsv"):
    """
    Download protein-protein interactions from STRING database
    
    Args:
        species: NCBI taxonomy ID (9606 = human, 10090 = mouse)
        score_threshold: Minimum interaction confidence (0-1000, default 400 = medium confidence)
        output_file: Output filename
    """
    print(f"Downloading STRING interactions for species {species}...")
    print(f"Confidence threshold: {score_threshold}/1000")
    
    # STRING download URL
    string_url = f"https://stringdb-downloads.org/download/protein.links.v12.0/{species}.protein.links.v12.0.txt.gz"
    
    try:
        print("Fetching STRING data (this may take a few minutes)...")
        response = requests.get(string_url, stream=True, timeout=300)
        response.raise_for_status()
        
        # Read gzipped content
        with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as gz_file:
            df = pd.read_csv(gz_file, sep=' ')
        
        print(f"Downloaded {len(df)} total interactions")
        
        # Filter by confidence score
        df_filtered = df[df['combined_score'] >= score_threshold].copy()
        print(f"After confidence filtering: {len(df_filtered)} interactions")
        
        # Clean gene names (remove species prefix)
        df_filtered['gene1'] = df_filtered['protein1'].str.replace(f'{species}.', '', regex=False)
        df_filtered['gene2'] = df_filtered['protein2'].str.replace(f'{species}.', '', regex=False)
        
        # Select and save relevant columns
        output_df = df_filtered[['gene1', 'gene2', 'combined_score']].copy()
        output_df['confidence'] = output_df['combined_score'] / 1000.0  # Convert to 0-1 scale
        
        # Save to file
        output_df[['gene1', 'gene2', 'confidence']].to_csv(output_file, sep='\t', index=False)
        print(f"✅ Saved {len(output_df)} STRING interactions to {output_file}")
        
        return output_file
        
    except Exception as e:
        print(f"❌ Error downloading STRING interactions: {e}")
        return None

def download_biogrid_interactions(output_file="biogrid_interactions.tsv"):
    """
    Download interactions from BioGRID database
    Note: BioGRID requires registration for bulk downloads, so this uses their REST API
    """
    print("Downloading BioGRID interactions...")
    
    try:
        # BioGRID REST API (limited but doesn't require registration)
        # This gets a sample of interactions - for full dataset, need to register
        base_url = "https://webservice.thebiogrid.org/interactions"
        
        # Parameters for human interactions
        params = {
            'accesskey': 'no_key_needed_for_small_queries',  # Small queries don't need key
            'format': 'json',
            'taxonA': 9606,  # Human
            'taxonB': 9606,  # Human
            'includeInteractors': 'true',
            'max': 10000  # Limit for API without key
        }
        
        print("Note: Using BioGRID REST API (limited to 10k interactions)")
        print("For full dataset, register at https://webservice.thebiogrid.org/")
        
        response = requests.get(base_url, params=params, timeout=60)
        
        if response.status_code == 200:
            data = response.json()
            
            interactions = []
            for interaction_id, interaction_data in data.items():
                gene1 = interaction_data.get('OFFICIAL_SYMBOL_A', '')
                gene2 = interaction_data.get('OFFICIAL_SYMBOL_B', '')
                
                if gene1 and gene2 and gene1 != gene2:
                    interactions.append({
                        'gene1': gene1,
                        'gene2': gene2,
                        'confidence': 1.0  # BioGRID doesn't provide confidence scores
                    })
            
            if interactions:
                df = pd.DataFrame(interactions)
                df.to_csv(output_file, sep='\t', index=False)
                print(f"✅ Saved {len(interactions)} BioGRID interactions to {output_file}")
                return output_file
            else:
                print("❌ No BioGRID interactions found")
                return None
        else:
            print(f"❌ BioGRID API error: {response.status_code}")
            return None
            
    except Exception as e:
        print(f"❌ Error downloading BioGRID interactions: {e}")
        return None

def download_intact_interactions(output_file="intact_interactions.tsv"):
    """
    Download interactions from IntAct database
    """
    print("Downloading IntAct interactions...")
    
    try:
        # IntAct PSI-MITAB format download
        intact_url = "https://ftp.ebi.ac.uk/pub/databases/intact/current/psimitab/intact.txt"
        
        print("Fetching IntAct data (this may take several minutes)...")
        response = requests.get(intact_url, stream=True, timeout=600)
        response.raise_for_status()
        
        # Read the large file in chunks
        chunk_list = []
        for chunk in pd.read_csv(io.StringIO(response.text), sep='\t', chunksize=10000):
            # Filter for human interactions
            human_chunk = chunk[
                (chunk['Taxid interactor A'].str.contains('taxid:9606', na=False)) &
                (chunk['Taxid interactor B'].str.contains('taxid:9606', na=False))
            ].copy()
            
            if len(human_chunk) > 0:
                chunk_list.append(human_chunk)
            
            if len(chunk_list) >= 5:  # Limit to avoid memory issues
                break
        
        if chunk_list:
            df = pd.concat(chunk_list, ignore_index=True)
            
            # Extract gene names from complex identifiers
            def extract_gene_name(identifier_str):
                if pd.isna(identifier_str):
                    return ''
                # Look for gene names in the identifier string
                parts = str(identifier_str).split('|')
                for part in parts:
                    if 'uniprotkb:' in part.lower():
                        return part.split(':')[-1].split('(')[0]
                return ''
            
            df['gene1'] = df['Alt IDs interactor A'].apply(extract_gene_name)
            df['gene2'] = df['Alt IDs interactor B'].apply(extract_gene_name)
            
            # Filter valid gene pairs
            valid_interactions = df[
                (df['gene1'] != '') & 
                (df['gene2'] != '') & 
                (df['gene1'] != df['gene2'])
            ][['gene1', 'gene2']].copy()
            
            valid_interactions['confidence'] = 1.0
            
            # Remove duplicates
            valid_interactions = valid_interactions.drop_duplicates()
            
            valid_interactions.to_csv(output_file, sep='\t', index=False)
            print(f"✅ Saved {len(valid_interactions)} IntAct interactions to {output_file}")
            return output_file
        else:
            print("❌ No IntAct interactions found")
            return None
            
    except Exception as e:
        print(f"❌ Error downloading IntAct interactions: {e}")
        return None

def create_ddr_interactions(output_file="ddr_interactions.tsv"):
    """
    Create a curated list of DNA Damage Response interactions
    Based on literature and pathway databases
    """
    print("Creating curated DDR interactions...")
    
    # Curated DDR interactions from literature
    ddr_interactions = [
        # Core DDR proteins
        ('TP53', 'MDM2'),
        ('TP53', 'ATM'),
        ('TP53', 'ATR'),
        ('TP53', 'CHEK1'),
        ('TP53', 'CHEK2'),
        
        # BRCA pathway
        ('BRCA1', 'BRCA2'),
        ('BRCA1', 'RAD51'),
        ('BRCA1', 'BARD1'),
        ('BRCA1', 'ATM'),
        ('BRCA2', 'RAD51'),
        ('BRCA2', 'PALB2'),
        
        # ATM signaling
        ('ATM', 'CHEK2'),
        ('ATM', 'H2AFX'),
        ('ATM', 'NBN'),
        ('ATM', 'MRE11A'),
        ('ATM', 'RAD50'),
        
        # ATR signaling  
        ('ATR', 'CHEK1'),
        ('ATR', 'RPA1'),
        ('ATR', 'ATRIP'),
        
        # Homologous recombination
        ('RAD51', 'RAD52'),
        ('RAD51', 'RAD54L'),
        ('RAD51', 'DMC1'),
        
        # MRN complex
        ('MRE11A', 'RAD50'),
        ('MRE11A', 'NBN'),
        ('RAD50', 'NBN'),
        
        # PARP pathway
        ('PARP1', 'PARP2'),
        ('PARP1', 'XRCC1'),
        ('PARP1', 'LIG3'),
        
        # Base excision repair
        ('XRCC1', 'POLB'),
        ('XRCC1', 'LIG3'),
        ('XRCC1', 'PNKP'),
        
        # Non-homologous end joining
        ('XRCC6', 'XRCC5'),  # KU70-KU80
        ('XRCC6', 'PRKDC'),   # KU70-DNA-PKcs
        ('XRCC5', 'PRKDC'),   # KU80-DNA-PKcs
        ('LIG4', 'XRCC4'),
        ('LIG4', 'NHEJ1'),    # LIG4-XLF
        
        # Mismatch repair
        ('MSH2', 'MSH6'),
        ('MSH2', 'MSH3'),
        ('MLH1', 'PMS2'),
        ('MLH1', 'PMS1'),
        
        # Cell cycle checkpoints
        ('CHEK1', 'CDC25A'),
        ('CHEK2', 'CDC25A'),
        ('CHEK2', 'CDC25C'),
        
        # Additional DDR interactions
        ('53BP1', 'BRCA1'),
        ('RIF1', '53BP1'),
        ('TOPBP1', 'ATR'),
    ]
    
    # Create DataFrame
    df = pd.DataFrame(ddr_interactions, columns=['gene1', 'gene2'])
    df['confidence'] = 0.9  # High confidence for curated interactions
    
    # Save to file
    df.to_csv(output_file, sep='\t', index=False)
    print(f"✅ Created {len(ddr_interactions)} curated DDR interactions in {output_file}")
    
    return output_file

def combine_interaction_sources(*file_paths, output_file="combined_interactions.tsv", 
                              min_confidence=0.4, max_interactions=50000):
    """
    Combine multiple interaction sources into one file
    """
    print("Combining interaction sources...")
    
    all_interactions = []
    
    for file_path in file_paths:
        if file_path and Path(file_path).exists():
            try:
                df = pd.read_csv(file_path, sep='\t')
                print(f"  Loading {len(df)} interactions from {file_path}")
                
                # Standardize column names
                if 'gene1' in df.columns and 'gene2' in df.columns:
                    df_subset = df[['gene1', 'gene2']].copy()
                    if 'confidence' in df.columns:
                        df_subset['confidence'] = df['confidence']
                    else:
                        df_subset['confidence'] = 1.0
                    
                    all_interactions.append(df_subset)
                    
            except Exception as e:
                print(f"  ❌ Error loading {file_path}: {e}")
    
    if not all_interactions:
        print("❌ No valid interaction files found")
        return None
    
    # Combine all sources
    combined_df = pd.concat(all_interactions, ignore_index=True)
    print(f"Combined total: {len(combined_df)} interactions")
    
    # Remove self-interactions
    combined_df = combined_df[combined_df['gene1'] != combined_df['gene2']].copy()
    
    # Filter by confidence
    if min_confidence > 0:
        combined_df = combined_df[combined_df['confidence'] >= min_confidence].copy()
        print(f"After confidence filter (≥{min_confidence}): {len(combined_df)}")
    
    # Remove duplicates (considering both directions)
    def normalize_pair(row):
        return tuple(sorted([row['gene1'], row['gene2']]))
    
    combined_df['pair'] = combined_df.apply(normalize_pair, axis=1)
    combined_df = combined_df.drop_duplicates(subset=['pair']).drop('pair', axis=1)
    print(f"After removing duplicates: {len(combined_df)}")
    
    # Limit number of interactions if specified
    if max_interactions and len(combined_df) > max_interactions:
        # Sort by confidence and take top interactions
        combined_df = combined_df.sort_values('confidence', ascending=False).head(max_interactions)
        print(f"Limited to top {max_interactions} interactions by confidence")
    
    # Save combined file
    combined_df[['gene1', 'gene2', 'confidence']].to_csv(output_file, sep='\t', index=False)
    print(f"✅ Saved {len(combined_df)} combined interactions to {output_file}")
    
    return output_file

def download_all_interactions(output_dir="interactions_data", species=9606):
    """
    Download interactions from all available sources
    """
    print("="*60)
    print("DOWNLOADING BIOLOGICAL INTERACTIONS")
    print("="*60)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    downloaded_files = []
    
    # 1. Download STRING interactions
    print("\n1. STRING Database:")
    string_file = output_path / "string_interactions.tsv"
    result = download_string_interactions(species=species, output_file=str(string_file))
    if result:
        downloaded_files.append(result)
    
    # 2. Create curated DDR interactions
    print("\n2. Curated DDR Interactions:")
    ddr_file = output_path / "ddr_interactions.tsv"
    result = create_ddr_interactions(output_file=str(ddr_file))
    if result:
        downloaded_files.append(result)
    
    # 3. Try BioGRID (limited)
    print("\n3. BioGRID Database:")
    biogrid_file = output_path / "biogrid_interactions.tsv"
    result = download_biogrid_interactions(output_file=str(biogrid_file))
    if result:
        downloaded_files.append(result)
    
    # 4. Combine all sources
    print("\n4. Combining Sources:")
    if downloaded_files:
        combined_file = output_path / "combined_interactions.tsv"
        final_file = combine_interaction_sources(
            *downloaded_files, 
            output_file=str(combined_file),
            min_confidence=0.4,
            max_interactions=50000
        )
        
        print(f"\n✅ Final combined interactions file: {final_file}")
        return final_file
    else:
        print("❌ No interaction files were successfully downloaded")
        return None

if __name__ == "__main__":
    # Download all available interactions
    final_interactions_file = download_all_interactions(
        output_dir="interactions_data",
        species=9606  # Human
    )
    
    if final_interactions_file:
        print(f"\n🎉 Success! Use this file in your analysis:")
        print(f"   interaction_file = '{final_interactions_file}'")
        
        # Quick preview
        try:
            df = pd.read_csv(final_interactions_file, sep='\t')
            print(f"\nPreview of {final_interactions_file}:")
            print(df.head())
            print(f"\nTotal interactions: {len(df)}")
            print(f"Unique genes: {len(set(df['gene1'].tolist() + df['gene2'].tolist()))}")
        except:
            pass
    else:
        print("\n❌ Failed to download interactions")