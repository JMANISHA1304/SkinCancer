import pandas as pd
import numpy as np

def analyze_classes():
    csv_path = 'd:/Sem04/thesis_project/data/raw/MILK10k_Training_Supplement.csv'
    df = pd.read_csv(csv_path)
    
    malignants = ['melanoma', 'basal cell', 'squamous cell']
    
    def make_target(text):
        if pd.isna(text): return 0
        t = str(text).lower()
        if any(m in t for m in malignants):
            return 1
        return 0
    
    df['target'] = df['diagnosis_full'].apply(make_target)
    counts = df['target'].value_counts()
    percent = df['target'].value_counts(normalize=True) * 100
    
    print("Class Distribution Analysis:")
    print("-" * 30)
    for cls, count in counts.items():
        name = "Malignant (1)" if cls == 1 else "Benign (0)"
        print(f"{name:15}: {count:5} samples ({percent[cls]:.2f}%)")
        
    # Calculate pos_weight for BCEWithLogitsLoss
    # pos_weight = num_negative / num_positive
    num_neg = counts[0]
    num_pos = counts[1]
    pos_weight = num_neg / num_pos
    print("-" * 30)
    print(f"Recommended pos_weight: {pos_weight:.4f}")

if __name__ == '__main__':
    analyze_classes()
