"""
Text Preprocessing Module
Handles cleaning and normalization of customer messages
"""
import re
import pandas as pd
import numpy as np
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """
    Preprocesses text data for clustering.
    Designed for banking chatbot messages.
    """
    def __init__(self,
                 lowercase: bool = True,
                 remove_extra_spaces: bool = True,
                 remove_urls: bool = True,
                 min_text_length: int = 2,
                 remove_duplicates: bool = True):
        """
        Initialize preprocessor with configuration.
        
        Args:
            lowercase: Convert all text to lowercase
            remove_extra_spaces: Remove multiple spaces
            remove_urls: Remove URLs from text
            min_text_length: Minimum word count to keep message
            remove_duplicates: Remove duplicate messages
        """
        self.lowercase = lowercase
        self.remove_extra_spaces = remove_extra_spaces
        self.remove_urls = remove_urls
        self.min_text_length = min_text_length
        self.remove_duplicates = remove_duplicates

    def clean_text(self, text: str) -> str:
        """
        Clean individual text message.

        Args:
            text: Raw text message
        Returns:
            Cleaned text message
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        if self.remove_urls:
            text = re.sub(r'http\S+|www\.\S+', '',text)

        # Remove extra spaces
        if self.remove_extra_spaces:
            text = re.sub(r'\s+', ' ', text)

        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Strip leading/trailing whitespace
        text = text.strip()

        return text
    
    def meets_length_requirement(self, text: str) -> bool:
        """
        Check if text meets minimum length requirement.
        
        Args:
            text: Text to check
            
        Returns:
            True if text is long enough
        """
        word_count = len(text.split())
        return word_count >= self.min_text_length
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_col: str = 'text',
                             label_col: str = 'label') -> Tuple[pd.DataFrame, dict]:
        """
        Preprocess entire dataframe.
        
        Args:
            df: Input dataframe
            text_col: Name of text column
            label_col: Name of label column
            
        Returns:
            Tuple of (processed_df, stats_dict)
        """
        logger.info("  Starting preprocessing...")

        initial_count = len(df)
        stats = {'initial_count': initial_count}

        # Create copy to avoid modifying original
        df_processed = df.copy()

        # 1. Clean text
        logger.info("  Cleaning text...")
        df_processed[text_col] = df_processed[text_col].apply(self.clean_text)

        # 2. Remove empty strings
        df_processed = df_processed[df_processed[text_col] != '']
        empty_removed = initial_count - len(df_processed)
        stats['empty_removed'] = empty_removed
        logger.info(f"  Removed {empty_removed} empty messages")

        # 3. Remove messages below minimum length
        logger.info(f"  Filtering by minimum length ({self.min_text_length} words)...")
        df_processed = df_processed[
            df_processed[text_col].apply(self.meets_length_requirement)
        ]
        short_removed = initial_count - empty_removed - len(df_processed)
        stats['short_removed'] = short_removed
        logger.info(f"  Removed {short_removed} messages below minimum length")

        # 4. Remove duplicates (keep first occurrence)
        if self.remove_duplicates:
            logger.info("  Removing duplicates...")
            before_dedup = len(df_processed)

            # Remove duplicates based on text only
            df_processed = df_processed.drop_duplicates(subset=[text_col], keep='first')

            duplicates_removed = before_dedup - len(df_processed)
            stats['duplicates_removed'] = duplicates_removed
            logger.info(f"  Removed {duplicates_removed} duplicate messages")

        # 5. Reset index
        df_processed = df_processed.reset_index(drop=True)

        # Final statistics
        stats['final_count'] = len(df_processed)
        stats['total_removed'] = initial_count - len(df_processed)
        stats['removal_percentage'] = (stats['total_removed'] / initial_count) * 100

        logger.info("\nPreprocessing Summary:")
        logger.info(f"  Initial messages: {stats['initial_count']:,}")
        logger.info(f"  Final messages: {stats['final_count']:,}")
        logger.info(f"  Removed: {stats['total_removed']:,} ({stats['removal_percentage']:.2f}%)")
        logger.info(f"    - Empty: {stats['empty_removed']}")
        logger.info(f"    - Too short: {stats['short_removed']}")
        logger.info(f"    - Duplicates: {stats['duplicates_removed']}")

        return df_processed, stats
    
    def save_processed_data(self, df: pd.DataFrame, output_path: str):
        """
        Save preprocessed data to CSV.
        
        Args:
            df: Processed dataframe
            output_path: Path to save file
        """
        df.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"  Saved preprocessed data to: {output_path}")

def load_and_preprocess(input_path: str, 
                       output_path: str,
                       config: dict = None) -> Tuple[pd.DataFrame, dict]:
    """
    Convenience function to load and preprocess data.
    
    Args:
        input_path: Path to input CSV
        output_path: Path to save processed CSV
        config: Configuration dictionary
        
    Returns:
        Tuple of (processed_df, stats)
    """
    # Default config
    if config is None:
        config = {
            'lowercase': True,
            'remove_extra_spaces': True,
            'remove_urls': True,
            'min_text_length': 2,
            'remove_duplicates': True
        }
    
    # Load data
    logger.info(f"  Loading data from: {input_path}")
    df = pd.read_csv(input_path, encoding='utf-8')
    logger.info(f"  Loaded {len(df):,} messages")
    
    # Create preprocessor
    preprocessor = TextPreprocessor(**config)
    
    # Preprocess
    df_processed, stats = preprocessor.preprocess_dataframe(df)
    
    # Save
    preprocessor.save_processed_data(df_processed, output_path)
    
    return df_processed, stats


if __name__ == "__main__":
    """
    Test the preprocessor independently
    """
    # Test with your cleaned data
    input_path = "data/processed/user_logs_cleaned.csv"
    output_path = "data/processed/preprocessed_data.csv"
    
    df_processed, stats = load_and_preprocess(input_path, output_path)
    
    print("\n" + "="*80)
    print("PREPROCESSING TEST COMPLETE")
    print("="*80)
    print(f"\nProcessed {len(df_processed):,} messages")
    print("\nSample processed messages:")
    print(df_processed['text'].head(10).to_string())