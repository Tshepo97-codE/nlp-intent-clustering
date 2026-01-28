"""
Robust CSV Loader with Error Handling
Fixes parsing issues in user_logs.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("FIXING CSV PARSING ISSUES & DATA EXPLORATION")
print("="*80)

# Try multiple parsing strategies
print("\n1. ATTEMPTING TO LOAD DATA WITH ROBUST PARSING...")

# Strategy 1: Try standard loading with error handling
try:
    print("\nAttempt 1: Standard pandas read_csv...")
    df = pd.read_csv('data/raw/user_logs.csv', encoding='utf-8')
    print("✓ Success with standard loading!")
except Exception as e:
    print(f"✗ Failed: {e}")
    
    # Strategy 2: Try with different quoting and error handling
    try:
        print("\nAttempt 2: Using on_bad_lines='skip'...")
        df = pd.read_csv('data/raw/user_logs.csv', 
                        encoding='utf-8',
                        on_bad_lines='skip',  # Skip bad rows
                        engine='python')
        print(f"✓ Success! Loaded {len(df)} rows (some may have been skipped)")
    except Exception as e:
        print(f"✗ Failed: {e}")
        
        # Strategy 3: Try with different delimiter handling
        try:
            print("\nAttempt 3: Using quoting=csv.QUOTE_ALL...")
            import csv
            df = pd.read_csv('data/raw/user_logs.csv',
                           encoding='utf-8',
                           quoting=csv.QUOTE_ALL,
                           on_bad_lines='skip',
                           engine='python')
            print(f"✓ Success! Loaded {len(df)} rows")
        except Exception as e:
            print(f"✗ All attempts failed. Error: {e}")
            print("\nPlease check if user_logs.csv is properly formatted.")
            exit(1)

# Basic validation
print("\n2. DATA VALIDATION")
print("-" * 80)
print(f"Rows loaded: {len(df):,}")
print(f"Columns: {list(df.columns)}")

# Check if we have the expected columns
expected_cols = ['text', 'label']
if not all(col in df.columns for col in expected_cols):
    print(f"⚠️ WARNING: Expected columns {expected_cols}, got {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    
    # Try to auto-detect correct columns
    if len(df.columns) >= 2:
        print("\nAttempting to rename columns...")
        df.columns = ['text', 'label'] + list(df.columns[2:])
        print(f"✓ Renamed to: {list(df.columns)}")

# Remove any completely empty rows
initial_rows = len(df)
df = df.dropna(how='all')
if len(df) < initial_rows:
    print(f"\n✓ Removed {initial_rows - len(df)} completely empty rows")

# Check for missing values in key columns
print("\n3. MISSING VALUE CHECK")
print("-" * 80)
print(df[['text', 'label']].isnull().sum())

# Remove rows with missing text or label
df_clean = df.dropna(subset=['text', 'label'])
if len(df_clean) < len(df):
    print(f"\n✓ Removed {len(df) - len(df_clean)} rows with missing text/label")
    df = df_clean

# Convert to string and strip whitespace
df['text'] = df['text'].astype(str).str.strip()
df['label'] = df['label'].astype(str).str.strip()

# Remove empty strings
df = df[(df['text'] != '') & (df['label'] != '')]

print(f"\n✓ Clean dataset: {len(df):,} rows")

# Save cleaned data
print("\n4. SAVING CLEANED DATA")
print("-" * 80)
df.to_csv('data/processed/user_logs_cleaned.csv', index=False, encoding='utf-8')
print("✓ Saved to: data/processed/user_logs_cleaned.csv")

# Now do the full exploration
print("\n" + "="*80)
print("DATA EXPLORATION ON CLEANED DATA")
print("="*80)

# Display first few rows
print("\n5. SAMPLE DATA (First 10 rows)")
print("-" * 80)
print(df.head(10).to_string())

# Label distribution
print("\n6. INTENT LABEL DISTRIBUTION")
print("-" * 80)
label_counts = df['label'].value_counts()
print(f"Number of unique intents: {df['label'].nunique()}")
print(f"\nAll intents with their counts:")
for intent, count in label_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  {intent:30s}: {count:5d} ({percentage:5.2f}%)")

# Text length analysis
print("\n7. TEXT LENGTH STATISTICS")
print("-" * 80)
df['text_length'] = df['text'].str.len()
df['word_count'] = df['text'].str.split().str.len()

print(f"\nCharacter count statistics:")
print(df['text_length'].describe())
print(f"\nWord count statistics:")
print(df['word_count'].describe())

# Show examples
print(f"\n5 Shortest messages:")
shortest = df.nsmallest(5, 'text_length')[['text', 'label', 'text_length']]
for idx, row in shortest.iterrows():
    print(f"  [{row['label']:20s}] \"{row['text'][:50]}\" ({row['text_length']} chars)")

print(f"\n5 Longest messages:")
longest = df.nlargest(5, 'text_length')[['text', 'label', 'text_length']]
for idx, row in longest.iterrows():
    print(f"  [{row['label']:20s}] \"{row['text'][:50]}...\" ({row['text_length']} chars)")

# Check for duplicates
print("\n8. DUPLICATE DETECTION")
print("-" * 80)
duplicates = df.duplicated(subset=['text'], keep=False)
print(f"Duplicate messages: {duplicates.sum()} ({duplicates.sum()/len(df)*100:.2f}%)")

if duplicates.sum() > 0:
    print("\nSample duplicate messages:")
    dup_texts = df[duplicates].groupby('text')['label'].apply(list).head(3)
    for text, labels in dup_texts.items():
        print(f"  \"{text[:60]}...\" -> Labels: {labels}")

# Class balance analysis
print("\n9. CLASS BALANCE ANALYSIS")
print("-" * 80)
max_class = label_counts.max()
min_class = label_counts.min()
imbalance_ratio = max_class / min_class
print(f"Largest class: {label_counts.index[0]} ({max_class} samples)")
print(f"Smallest class: {label_counts.index[-1]} ({min_class} samples)")
print(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}")

if imbalance_ratio > 10:
    print("⚠️  WARNING: Significant class imbalance detected!")
elif imbalance_ratio > 5:
    print("⚠️  Moderate class imbalance detected")
else:
    print("✓ Class distribution is relatively balanced")

# Sample texts per intent
print("\n10. SAMPLE MESSAGES PER INTENT")
print("-" * 80)
for intent in label_counts.head(5).index:
    print(f"\n[{intent}]")
    samples = df[df['label'] == intent]['text'].sample(min(3, len(df[df['label'] == intent])))
    for i, text in enumerate(samples, 1):
        print(f"  {i}. {text}")

# Data quality checks
print("\n11. DATA QUALITY CHECKS")
print("-" * 80)

# Very short texts
very_short = df[df['word_count'] < 2]
print(f"Messages with < 2 words: {len(very_short)} ({len(very_short)/len(df)*100:.2f}%)")

# Check for URLs
df['has_url'] = df['text'].str.contains('http|www', case=False, regex=True, na=False)
print(f"Messages with URLs: {df['has_url'].sum()}")

# Check for numbers
df['has_numbers'] = df['text'].str.contains(r'\d', regex=True, na=False)
print(f"Messages with numbers: {df['has_numbers'].sum()} ({df['has_numbers'].sum()/len(df)*100:.2f}%)")

# Check for special patterns (banking-specific)
df['has_currency'] = df['text'].str.contains(r'R\d+|\$\d+|£\d+', regex=True, na=False)
print(f"Messages with currency symbols: {df['has_currency'].sum()}")

# Summary
print("\n" + "="*80)
print("KEY INSIGHTS SUMMARY")
print("="*80)
print(f"✓ Dataset size: {len(df):,} messages")
print(f"✓ Number of unique intents: {df['label'].nunique()}")
print(f"✓ Average message length: {df['word_count'].mean():.1f} words ({df['text_length'].mean():.1f} characters)")
print(f"✓ Text length range: {df['word_count'].min():.0f} - {df['word_count'].max():.0f} words")
print(f"✓ Most common intent: '{label_counts.index[0]}' ({label_counts.iloc[0]} messages, {(label_counts.iloc[0]/len(df)*100):.1f}%)")
print(f"✓ Least common intent: '{label_counts.index[-1]}' ({label_counts.iloc[-1]} messages, {(label_counts.iloc[-1]/len(df)*100):.2f}%)")
print(f"✓ Class imbalance ratio: {imbalance_ratio:.2f}")
print(f"✓ Duplicate messages: {duplicates.sum()}")

# Recommendations
print("\n" + "="*80)
print("RECOMMENDATIONS FOR CLUSTERING")
print("="*80)

if df['word_count'].mean() < 10:
    print("✓ 1. Short text confirmed: Use sentence-transformers (SBERT)")
else:
    print("✓ 1. Medium-length text: SBERT still recommended")

if imbalance_ratio > 5:
    print("⚠️  2. Class imbalance: Use stratified evaluation")

if duplicates.sum() > len(df) * 0.01:
    print("⚠️  3. Remove duplicates before clustering")

print(f"✓ 4. Dataset size ({len(df):,}) is ideal for HDBSCAN")
print("✓ 5. CPU mode is sufficient for this dataset size")
print(f"✓ 6. Recommend min_cluster_size={max(5, len(df)//1000)} based on dataset size")

print("\n" + "="*80)
print("DATA EXPLORATION COMPLETE - READY FOR NEXT PHASE")
print("="*80)

# Create a summary dict for later use
summary = {
    'total_messages': len(df),
    'unique_intents': df['label'].nunique(),
    'avg_words': df['word_count'].mean(),
    'avg_chars': df['text_length'].mean(),
    'imbalance_ratio': imbalance_ratio,
    'duplicates': duplicates.sum(),
    'has_urls': df['has_url'].sum(),
    'has_currency': df['has_currency'].sum()
}

print("\nNext Step: Review the output above and confirm you're ready to build the preprocessing pipeline!")
print("\nWhen ready, tell me:")
print("  1. How many unique intents were found?")
print("  2. What's the average message length?")
print("  3. Any surprising patterns you noticed?")