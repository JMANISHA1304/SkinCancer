import pandas as pd
import os
import sys

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.config import TRAIN_METADATA_CSV, TRAIN_SUPPLEMENT_CSV

def calculate_weights():
    if not os.path.exists(TRAIN_METADATA_CSV) or not os.path.exists(TRAIN_SUPPLEMENT_CSV):
        print("Required CSV files not found.")
        return

    df = pd.read_csv(TRAIN_METADATA_CSV)
    sup_df = pd.read_csv(TRAIN_SUPPLEMENT_CSV)
    
    # Merge for labels
    df = pd.merge(df, sup_df[['isic_id', 'diagnosis_full']], on='isic_id', how='left')
    
    def make_target(text):
        if pd.isna(text): return 0
        t = str(text).lower()
        malignants = ['melanoma', 'basal cell', 'squamous cell']
        if any(m in t for m in malignants):
            return 1
        return 0
    
    df['target'] = df['diagnosis_full'].apply(make_target)
    counts = df['target'].value_counts().to_dict()
    
    neg = counts.get(0, 0)
    pos = counts.get(1, 0)
    
    print(f"Negative samples (Benign): {neg}")
    print(f"Positive samples (Malignant): {pos}")
    
    if pos > 0:
        pos_weight = neg / pos
        print(f"Recommended pos_weight: {pos_weight:.4f}")
    else:
        print("No positive samples found to calculate weight.")

if __name__ == '__main__':
    calculate_weights()
