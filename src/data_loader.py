import os
import re
import pandas as pd
import numpy as np
import nltk

# Download NLTK data if not already available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords

# Define columns according to the LIAR dataset README
COLUMNS = [
    'id', 'label', 'statement', 'subjects', 'speaker', 'job_title', 
    'state_info', 'party', 'barely_true_cnt', 'false_cnt', 
    'half_true_cnt', 'mostly_true_cnt', 'pants_on_fire_cnt', 'context'
]

# Stopwords set
STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    """
    Cleans raw input text:
    - Lowercase
    - Removes URLs
    - Removes punctuation and special characters
    - Removes stopwords
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags if any
    text = re.sub(r'<.*?>', '', text)
    
    # Remove special characters, punctuation, and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords
    words = text.split()
    cleaned_words = [word for word in words if word not in STOPWORDS]
    
    return " ".join(cleaned_words)

def map_label_binary(label):
    """
    Maps 6-class LIAR labels to binary:
    - pants-fire, false, barely-true -> Fake (0)
    - mostly-true, true -> Real (1)
    """
    label = str(label).strip().lower()
    if label in ['pants-fire', 'false', 'barely-true']:
        return 0
    elif label in ['mostly-true', 'true']:
        return 1
    else:
        # Fallback for unexpected labels
        return 0

def load_dataset_file(filepath):
    """
    Loads a single TSV file of the LIAR dataset, applies column names, 
    and handles missing values.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    
    df = pd.read_csv(filepath, sep='\t', header=None, names=COLUMNS, keep_default_na=False)
    
    # Replace empty string representations with actual NaN or defaults for count columns
    count_cols = ['barely_true_cnt', 'false_cnt', 'half_true_cnt', 'mostly_true_cnt', 'pants_on_fire_cnt']
    for col in count_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
        
    return df

def build_speaker_profiles(df_train, true_counts_dict):
    """
    Calculates speaker reliability dictionary based on training set history.
    S_rel = (mostly_true + true_val) / (barely_true + false + half_true + mostly_true + pants_on_fire + true_val + epsilon)
    """
    speaker_profiles = {}
    
    # Add temporary true_cnt column mapped from our dictionary for proper grouping
    df_train_copy = df_train.copy()
    df_train_copy['true_cnt'] = df_train_copy['speaker'].map(true_counts_dict).fillna(0).astype(int)
    
    # Group by speaker and sum the credit history counts
    grouped = df_train_copy.groupby('speaker').agg({
        'barely_true_cnt': 'first',
        'false_cnt': 'first',
        'half_true_cnt': 'first',
        'mostly_true_cnt': 'first',
        'pants_on_fire_cnt': 'first',
        'true_cnt': 'first'
    })
    
    for speaker, row in grouped.iterrows():
        if not speaker or speaker == '':
            continue
            
        barely_true = float(row['barely_true_cnt'])
        false_val = float(row['false_cnt'])
        half_true = float(row['half_true_cnt'])
        mostly_true = float(row['mostly_true_cnt'])
        pants_on_fire = float(row['pants_on_fire_cnt'])
        true_val = float(row['true_cnt'])
        
        # S_rel = (mostly_true + true_val) / (total_counts + epsilon)
        total = barely_true + false_val + half_true + mostly_true + pants_on_fire + true_val
        true_counts = mostly_true + true_val
        
        if total > 0:
            reliability = true_counts / (total + 1e-6)
        else:
            reliability = 0.5  # Neutral default for speakers with 0 history count
            
        speaker_profiles[str(speaker).lower()] = {
            'reliability': reliability,
            'history_count': total,
            'raw_counts': {
                'barely_true': barely_true,
                'false': false_val,
                'half_true': half_true,
                'mostly_true': mostly_true,
                'pants_on_fire': pants_on_fire,
                'true_cnt': true_val
            }
        }
        
    return speaker_profiles

def prepare_pipeline_data(data_dir):
    """
    Loads all sets (train, val, test), preprocesses them, maps binary labels,
    and returns DataFrames along with speaker profiles.
    """
    train_path = os.path.join(data_dir, 'train.tsv')
    val_path = os.path.join(data_dir, 'valid.tsv')
    test_path = os.path.join(data_dir, 'test.tsv')
    
    print(f"Loading datasets from {data_dir}...")
    df_train = load_dataset_file(train_path)
    df_val = load_dataset_file(val_path)
    df_test = load_dataset_file(test_path)
    
    # Critical Fix #1: Drop all rows where label == 'half-true'
    print("Applying Critical Fix #1: Dropping ambiguous 'half-true' statements...")
    df_train = df_train[df_train['label'].str.lower() != 'half-true'].copy()
    df_val = df_val[df_val['label'].str.lower() != 'half-true'].copy()
    df_test = df_test[df_test['label'].str.lower() != 'half-true'].copy()
    
    # Calculate 'true' counts frequency from the training set statements for each speaker
    # (Since 'true' counts are not pre-calculated in raw LIAR columns)
    true_counts_dict = df_train[df_train['label'].str.lower() == 'true'].groupby('speaker').size().to_dict()
    
    # Map true_cnt into DataFrames
    df_train['true_cnt'] = df_train['speaker'].map(true_counts_dict).fillna(0).astype(int)
    df_val['true_cnt'] = df_val['speaker'].map(true_counts_dict).fillna(0).astype(int)
    df_test['true_cnt'] = df_test['speaker'].map(true_counts_dict).fillna(0).astype(int)
    
    # Build speaker profiles from the training set
    speaker_profiles = build_speaker_profiles(df_train, true_counts_dict)
    
    # Add mapped labels
    df_train['binary_label'] = df_train['label'].apply(map_label_binary)
    df_val['binary_label'] = df_val['label'].apply(map_label_binary)
    df_test['binary_label'] = df_test['label'].apply(map_label_binary)
    
    # Preprocess statement texts
    print("Preprocessing text statements...")
    df_train['cleaned_statement'] = df_train['statement'].apply(clean_text)
    df_val['cleaned_statement'] = df_val['statement'].apply(clean_text)
    df_test['cleaned_statement'] = df_test['statement'].apply(clean_text)
    
    return df_train, df_val, df_test, speaker_profiles
