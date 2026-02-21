"""
Embedding Generation Module
Converts text to semantic vector representation using Sentence-BERT
"""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextEmbedder:
    """
    Generates semantic embeddings for text using Sentence-BERT.
    """

    def __init__(self,
                 model_name: str = 'all -MiniLM-L6-v2',
                 device: str = 'cpu',
                 batch_size: int = 64,
                 max_seq_length: int = 128,
                 normalize_embeddings: bool = True,
                 show_progress_bar: bool = True):
        """
        Initialize embedder with configuration.

        Args:
            model_name: Sentence-BERT model name
            device: 'cpu' or 'cuda'
            batch_size: Batch size for encoding
            max_seq_length: Maximum sequence length
            normalize_embeddings: Normalize embedding to unit length
            show_progress_bar: bool = Show progress during encoding
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.normalize_embeddings = normalize_embeddings
        self.show_progress_bar = show_progress_bar

        logger.info(f"  Initializing Sentence-BERT model: {model_name}")
        logger.info(f"  Device: {device}")

        # Load model
        self.model = SentenceTransformer(model_name, device=device)

        logger.info(f" Model loaded successfully!")
        logger.info(f" Embedding dimension: {self.model.get_sentence_embedding_dimension()}")

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings

        Returns:
            Numpy array of embeddings (n_samples, embedding_dim)
        """
        logger.info(f"  Generating embeddings for {len(texts):,} texts...")

        embeddings = self.model.encode(
            texts,
            batch_size = self.batch_size,
            show_progress_bar = self.show_progress_bar,
            normalize_embeddings = self.normalize_embeddings,
            convert_to_numpy = True
        )

        logger.info(f" Embeddings generated: shape {embeddings.shape}")
        return embeddings
    
    def encode_dataframe(self,
                         df: pd.DataFrame,
                         text_col: str = 'text') -> np.ndarray:
        """
        Generate embeddings for texts in a dataframe.

        Args:
            df Input dataframe
            text_col: Name of the text column

        Returns:
            Numpy array of embeddings
        """
        texts = df[text_col].tolist()
        return self.encode(texts)
    
    def save_embeddings(self, embeddings: np.ndarray, save_path: str):
        """
        Save embeddings to disk.

        Args:
            embeddings: Numpy array of embeddings
            save_path: Path to save file
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok = True)

        np.save(save_path, embeddings)
        logger.info(f" Embedding saved to: {save_path}")

    @staticmethod
    def load_embeddings(load_path: str) -> np.ndarray:
        """
        Load embeddings form disk.

        Args:
            load_path: Path to load file

        Returns:
            Numpy array of embeddings
        """
        logger.info(f"  Loading embeddings from: {load_path}")
        embeddings = np.load(load_path)
        logger.info(f"  Loaded embeddings: shape {embeddings.shape}")
        return embeddings
    
def generate_and_cache_embeddings(df: pd.DataFrame,
                                  cache_path: str,
                                  text_col: str = 'text',
                                  config: dict = None,
                                  force_regenerate: bool = False) -> np.ndarray:
    """
    Generate embeddings with caching support.

    Args:
        df: Input dataframe
        cache_path: Path to cache file
        text_col: Name of text column
        config:  Embedder configuration
        force_regenerate: Regenerate even if cache exists

    Returns:
        Numpy array of embeddings
    """
    # Default config
    if config is None:
        config = {
            'model_name': 'all-MiniLM-L6-v2',
            'device': 'cpu',
            'batch_size': 64,
            'max_seq_length': 128,
            'normalize_embeddings': True,
            'show_progress_bar': True
        }
    else:
        # Make a copy to avoid modifying the original
        config = config.copy()
    
    # Remove cache_path from config if present (it's not a TextEmbedder parameter)
    config.pop('cache_path', None)

    # Check if cache exists and we are not forcing regeneration
    if os.path.exists(cache_path) and not force_regenerate:
        logger.info("  Found cached embeddings!")
        embeddings = TextEmbedder.load_embeddings(cache_path)

        #Verify shape matches
        if embeddings.shape[0] == len(df):
            logger.info(f"  Cache valid, using cached embeddings")
            return embeddings
        else:
            logger.warning(f"Cache shape mismatch: {embeddings.shape[0]} vs {len(df)}")
            logger.info("Regenerating embeddings...")

    # Generate new embeddings
    embedder = TextEmbedder(**config)
    embeddings = embedder.encode_dataframe(df, text_col)

    # Save to cache
    embedder.save_embeddings(embeddings, cache_path)

    return embeddings

if __name__ == "__main__":
    """
    Test the embedder independently
    """
    import time

    # Load preprocessed data
    logger.info("Testing embedder module...")
    df = pd.read_csv("data/processed/preprocessed_data.csv")

    logger.info(f"\nGenerating embeddings for {len(df):,} messages...")

    # Measure time
    start_time = time.time()

    embeddings = generate_and_cache_embeddings(
        df=df,
        cache_path="models/saved_embeddings/embeddings.npy",
        force_regenerate = True # Force regeneration for testing
    )

    elapsed_time = time.time() - start_time

    print("\n" + "="*80)
    print("EMBEDDING GENERATION TEST COMPLETE")
    print("="*80)
    print(f"✓ Generated embeddings for {len(df):,} messages")
    print(f"✓ Embedding shape: {embeddings.shape}")
    print(f"✓ Time elapsed: {elapsed_time:.2f} seconds")
    print(f"✓ Speed: {len(df)/elapsed_time:.1f} messages/second")

    # Show sample embedding statistics
    print(f"\nEmbedding statistics:")
    print(f"  Mean: {embeddings.mean():.4f}")
    print(f"  Std: {embeddings.std():.4f}")
    print(f"  Min: {embeddings.min():.4f}")
    print(f"  Max: {embeddings.max():.4f}")
