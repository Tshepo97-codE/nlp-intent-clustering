"""
Main pipeline script
Runs the complete NLP Intent Clustering Pipeline
"""

import sys
import os
import time
import yaml
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

from preprocessor import load_and_preprocess
from embedder import generate_and_cache_embeddings
from clusterer import perform_clustering

import logging
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"✓ Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logger.warning(f"Config file not found at {config_path}, using defaults")
        return get_default_config()
    
def get_default_config() -> dict:
    """Get default configuration."""
    return {
        'data': {
            'raw_path': 'data/processed/user_logs_cleaned.csv',
            'processed_path': 'data/processed/preprocessed_data.csv',
            'results_path': 'data/results/clustered_output.csv',
            'text_column': 'text',
            'label_column': 'label'
        },
        'preprocessing': {
            'lowercase': True,
            'remove_extra_spaces': True,
            'remove_urls': True,
            'min_text_length': 2,
            'remove_duplicates': True
        },
        'embedding': {
            'model_name': 'all-MiniLM-L6-v2',
            'device': 'cpu',
            'batch_size': 64,
            'max_seq_length': 128,
            'normalize_embeddings': True,
            'show_progress_bar': True,
            'cache_path': 'models/saved_embeddings/embeddings.npy'
        },
        'dimensionality_reduction': {
            'n_components': 15,
            'n_neighbors': 15,
            'min_dist': 0.0,
            'metric': 'cosine',
            'random_state': 42,
            'n_jobs': -1
        },
        'clustering': {
            'min_cluster_size': 30,
            'min_samples': 10,
            'metric': 'euclidean',
            'cluster_selection_epsilon': 0.0,
            'core_dist_n_jobs': -1 
        }
    }

def main():
    """Run the complete clustering pipeline."""

    print("="*80)
    print("NLP INTENT CLUSTERING PIPELINE")
    print("="*80)
    print()

    # start timer
    start_time = time.time()

    # Load configuration
    config = get_default_config() # Using defaults for now

    # Create necessary directories
    os.makedirs('data/processed', exist_ok = True)
    os.makedirs('data/results', exist_ok = True)
    os.makedirs('models/saved_embeddings', exist_ok = True)

    # ================================================================
    # PHASE 1: PREPROCESSING
    # ================================================================
    print("\n" + "="*80)
    print("PHASE 1: PREPROCESSING")
    print("="*80)

    phase1_start = time.time()

    df_processed, preprocess_stats = load_and_preprocess(
        input_path = config['data']['raw_path'],
        output_path = config['data']['processed_path'],
        config = config['preprocessing']
    )

    phase1_time = time.time() - phase1_start
    print(f"\n✓ Phase 1 complete in {phase1_time:.2f} seconds")

    # ================================================================
    # PHASE 2: EMBEDDING GENERATION
    # ================================================================
    print("\n" + "="*80)
    print("PHASE 2: GENERATING SEMANTIC EMBEDDINGS")
    print("="*80)

    phase2_start = time.time()

    embeddings = generate_and_cache_embeddings(
        df = df_processed,
        cache_path = config['embedding']['cache_path'],
        text_col = config['data']['text_column'],
        config = config['embedding'],
        force_regenerate = False # Use cache if available
    )

    phase2_time = time.time() - phase2_start
    print(f"\n✓ Phase 2 complete in {phase2_time:.2f} seconds")

    # ================================================================
    # PHASE 3: CLUSTERING
    # ================================================================
    print("\n" + "="*80)
    print("PHASE 3: CLUSTERING EMBEDDINGS")
    print("="*80)

    phase3_start = time.time()

    # Combine UMAP and HDBSCAN configs
    clustering_config = {
        **config['dimensionality_reduction'],
        **config['clustering']
    }

    umap_embeddings, cluster_labels, clusterer = perform_clustering(
        embeddings = embeddings,
        config = clustering_config
    )

    phase3_time = time.time() - phase3_start
    print(f"\n✓ Phase 3 complete in {phase3_time:.2f} seconds")

    # ================================================================
    # PHASE 4: SAVE RESULTS
    # ================================================================
    print("\n" + "="*80)
    print("PHASE 4: SAVING RESULTS")
    print("="*80)

    # Add cluster labels to dataframe
    df_results = df_processed.copy()
    df_results['predicted_cluster'] = cluster_labels

    # Save Results
    results_path = config['data']['results_path']
    df_results.to_csv(results_path, index = False)
    print(f"\n✓ Results saved to {results_path}")

    # Save intermediate outputs
    np.save('models/umap_embeddings.npy', umap_embeddings)
    np.save('models/cluster_labels.npy', cluster_labels)
    print("✓ UMAP embeddings and cluster labels saved to models/")

    # ================================================================
    # SUMMARY
    # ================================================================
    total_time = time.time() - start_time

    print("\n" + "="*80)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*80)

    print("\nTiming:")
    print(f"  Phase 1 (Preprocessing):     {phase1_time:6.2f}s")
    print(f"  Phase 2 (Embedding):         {phase2_time:6.2f}s")
    print(f"  Phase 3 (Clustering):        {phase3_time:6.2f}s")
    print(f"  Total time:                  {total_time:6.2f}s")

    print("\nData:")
    print(f"  Input messages:           {preprocess_stats['initial_count']:,}")
    print(f"  Processed messages:       {preprocess_stats['final_count']:,}")
    print(f"  Removed:                  {preprocess_stats['total_removed']:,}")

    print("\nClustering:")
    info = clusterer.get_cluster_info()
    print(f"  Clusters discovered:           {info['n_clusters']}")
    print(f"  Noise points:                  {info['n_noise']} ({info['noise_percentage']:.2f}%)")
    print(f"  Avg cluster size:                {info['avg_cluster_size']:.1f}")
    print(f"  Cluster size range:              {info['min_cluster_size']} - {info['max_cluster_size']}")

    print("\nOutput files:")
    print(f"  ✓ {config['data']['processed_path']}")
    print(f"  ✓ {config['data']['results_path']}")
    print(f"  ✓ models/embeddings.npy")
    print(f"  ✓ models/umap_embeddings.npy")
    print(f"  ✓ models/cluster_labels.npy")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    
    print("\nNext steps:")
    print("1. Run evaluation script to compare with true labels")
    print("2. Generate visualizations")
    print("3. Analyze cluster quality")
    
    return df_results, embeddings, umap_embeddings, cluster_labels, clusterer


if __name__ == "__main__":
    """Execute the pipeline."""
    try:
        results = main()
        print("\n✓ All steps completed successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)