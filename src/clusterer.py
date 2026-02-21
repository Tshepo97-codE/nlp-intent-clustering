"""
Clustering Module
Performs dimensionality reduction and clustering on embeddings
"""

import numpy as np
import pandas as pd
from umap import UMAP
import hdbscan
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IntentClusterer:
    """
    Clusters text embeddings to discover intent groups.
    """

    def __init__(self,
                 # UMAP parameters
                 n_components: int = 15,
                 n_neighbors: int = 15,
                 min_dist: float = 0.0,
                 umap_metric: str = 'cosine',
                 # HDBSCAN parameters
                 min_cluster_size: int = 30,
                 min_samples: int = 10,
                 cluster_metric: str = 'euclidean',
                 cluster_selection_epsilon: float = 0.0,
                 # General 
                 random_state: int = 42,
                 n_jobs: int = -1):
        
        """
        Initialize clusterer with configuration.

        Args:
            n_components: UMAP dimensions
            n_neighbors: UMAP neighbors
            min_dist: UMAP minimum distance
            umap_metric: UMAP distance metric
            cluster_selection_epsilon: HDBSCAN epsilon
            random_state: Random seed
            n_jobs: Number of parallel jobs (-1 = all cores)
        """

        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.umap_metric = umap_metric
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_metric = cluster_metric
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.random_state = random_state
        self.n_jobs = n_jobs

        # Will be set after fitting
        self.umap_embeddings = None
        self.cluster_labels = None
        self.clusterer = None
        self.reducer = None

    def reduce_dimensions(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Reduce embedding dimensions using UMAP.

        Args:
            embeddings: High-dimensional embeddings

        Returns:
            Reduced embeddings
        """
        logger.info(f"  Reducing dimensions with UMAP...")
        logger.info(f"  Input shape: {embeddings.shape}")
        logger.info(f"  Target dimensions: {self.n_components}")

        self.reducer = UMAP(
            n_components = self.n_components,
            n_neighbors = self.n_neighbors,
            min_dist = self.min_dist,
            metric = self.umap_metric,
            random_state = self.random_state,
            n_jobs = 1,  # Must be 1 when random_state is set for reproducibility
            verbose = False
        )

        reduced = self.reducer.fit_transform(embeddings)

        logger.info(f"✓ Dimensionality reduction complete: {reduced.shape}")

        return reduced
    
    def cluster(self, reduced_embeddings: np.ndarray) -> np.ndarray:
        """
        Cluster reduced embeddings using HDBSCAN.

        Args:
            reduced_embeddings: UMAP-reduced embeddings

        Returns:
            Cluster labels (-1 for noise/outliers)
        """
        logger.info(f"  Clustering with HDBSCAN...")
        logger.info(f"  Min cluster size: {self.min_cluster_size}")
        logger.info(f"  Min samples: {self.min_samples}")

        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size = self.min_cluster_size,
            min_samples = self.min_samples,
            metric = self.cluster_metric,
            cluster_selection_epsilon = self.cluster_selection_epsilon,
            core_dist_n_jobs = self.n_jobs
        )

        labels = self.clusterer.fit_predict(reduced_embeddings)

        # Get clustering statistics
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        logger.info(f"✓ Clustering complete:")
        logger.info(f"  Clustering found: {n_clusters}")
        logger.info(f"  Noise points: {n_noise} ({n_noise/len(labels)*100:.2f}%)")

        return labels
    
    def fit_predict(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Complete pipeline: reduce dimensions and cluster.

        Args: 
            embeddings: High-dimensional embeddings 
        
        Returns: 
            Tuple of (umap_embeddings, cluster_labels)
        """
        logger.info("\n" + "="*80 + "\nSTARTING CLUSTERING PIPELINE\n" + "="*80)

        # Step 1. Dimensionality reduction
        self.umap_embeddings = self.reduce_dimensions(embeddings)

        # Step 2: Clustering
        self.cluster_labels = self.cluster(self.umap_embeddings)

        logger.info("\n✓ Clustering pipeline complete!")

        return self.umap_embeddings, self.cluster_labels
    
    def get_cluster_info(self) -> Dict:
        """
        Get information about the clustering results.

        Returns:
            Dictionary with clustering statistics
        """
        if self.cluster_labels is None:
            raise ValueError("Must run fit_predict first")
        
        n_clusters = len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0)
        n_noise = list(self.cluster_labels).count(-1)

        # Cluster sizes
        unique, counts = np.unique(self.cluster_labels[self.cluster_labels != -1],
                                   return_counts=True)
        cluster_sizes = dict(zip(unique, counts))

        info = {
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_percentage': (n_noise / len(self.cluster_labels)) * 100,
            'cluster_sizes': cluster_sizes,
            'avg_cluster_size': np.mean(counts) if len(counts) > 0 else 0,
            'min_cluster_size': np.min(counts) if len(counts) > 0 else 0,
            'max_cluster_size': np.max(counts) if len(counts) > 0 else 0
        }

        return info

def perform_clustering(embeddings: np.ndarray,
                       config: dict = None) -> Tuple[np.ndarray, np.ndarray, IntentClusterer]:
    """
    Convenience function to perform complete clustering.

    Args: 
        embeddings: High-dimensional embeddings
        config: Clustering configuration
    
    Returns:
        Tuple of (umap_embeddings, cluster_labels, clusterer)
    """

    # Defaults config optimized for 77 intent, 11K messages
    if config is None:
        config = {
            'n_components': 15,
            'n_neighbors': 15,
            'min_dist': 0.0,
            'umap_metric': 'cosine',
            'min_samples': 10,
            'cluster_metric': 'euclidean',
            'cluster_selection_epsilon': 0.0,
            'random_state': 42,
            'n_jobs': -1
        }
    else:
        # Make a copy to avoid modifying the original
        config = config.copy()
        
        # When dimensionality_reduction and clustering configs are merged,
        # the 'metric' from clustering overwrites the one from dimensionality_reduction.
        # We need to handle this properly:
        # - clustering.metric should be renamed to cluster_metric
        # - dimensionality_reduction.metric (cosine) should be set as umap_metric (use default if missing)
        if 'metric' in config:
            # This 'metric' is from clustering section (euclidean)
            config['cluster_metric'] = config.pop('metric')
        
        # Remove other config keys that aren't IntentClusterer parameters
        config.pop('method', None)  # Remove 'umap' or 'hdbscan' method keys
        config.pop('core_dist_n_jobs', None)  # HDBSCAN parameter not used by IntentClusterer

    clusterer = IntentClusterer(**config)
    umap_embeddings, cluster_labels = clusterer.fit_predict(embeddings)

    # Print summary
    info = clusterer.get_cluster_info()

    print("\n" + "="*80)
    print("CLUSTERING SUMMARY")
    print("="*80)
    print(f"Discovered clusters: {info['n_clusters']}")
    print(f"Noise points: {info['n_noise']} ({info['noise_percentage']:.2f}%)")
    print(f"Average cluster size: {info['avg_cluster_size']:.1f}")
    print(f"Cluster size range: {info['min_cluster_size']} - {info['max_cluster_size']}")
    
    return umap_embeddings, cluster_labels, clusterer

if __name__ == "__main__":
    """
    Test the clusterer independently
    """
    import time
    
    logger.info("Testing clusterer module...")
    
    # Load embeddings
    embeddings = np.load("models/saved_embeddings/embeddings.npy")
    logger.info(f"Loaded {len(embeddings):,} embeddings")
    
    # Measure time
    start_time = time.time()
    
    # Perform clustering
    umap_embeddings, cluster_labels, clusterer = perform_clustering(embeddings)
    
    elapsed_time = time.time() - start_time
    
    print(f"\n✓ Time elapsed: {elapsed_time:.2f} seconds")
    
    # Save results
    np.save("models/umap_embeddings.npy", umap_embeddings)
    np.save("models/cluster_labels.npy", cluster_labels)
    
    print("\n✓ Results saved:")
    print("  - models/umap_embeddings.npy")
    print("  - models/cluster_labels.npy")
