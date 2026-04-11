"""
MILK10k PyTorch Dataset definition.
"""
import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer

from .config import TRAIN_IMAGES_DIR, TRAIN_METADATA_CSV, BATCH_SIZE, NUM_WORKERS, PERSISTENT_WORKERS
from . import config
from .transforms import get_train_transforms, get_val_transforms

class MILK10kDataset(Dataset):
    """
    Custom Dataset class for the MILK10k (ISIC 2025) challenge.
    Loads images and clinical metadata.
    """
    def __init__(self, df, image_dir=config.PROCESSED_IMAGE_DIR, transform=None):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform
        
        print(f"Initializing Dataset with {len(self.df)} samples...")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. Load Pre-Resized Image (flattened structure in processed directory)
        img_name = str(row['isic_id'])
        if not img_name.endswith('.jpg'):
            img_name += '.jpg'
            
        img_path = os.path.join(self.image_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback for missing images (creates an empty white image to prevent crashing)
            image = Image.new('RGB', (224, 224), (255, 255, 255))
            
        if self.transform:
            image = self.transform(image)
            
        # 2. Extract clinical features array (pre-calculated in prepare_dataframes)
        clinical_features = row['clinical_features']
        clinical_tensor = torch.tensor(clinical_features, dtype=torch.float32)
        
        # 3. Extract target label (assumes 'target' column or mapped 'diagnosis' column exists)
        label = 0
        if 'target_encoded' in row:
            label = row['target_encoded']
        elif 'target' in row:
            label = row['target']
            
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return image, clinical_tensor, label_tensor


def prepare_dataframes(csv_path):
    """
    Loads CSV, cleans missing values, fits a scaler/encoder, 
    and returns DataFrames ready for splitting.
    """
    import pickle
    cache_path = os.path.join(config.PROCESSED_DATA_DIR, 'metadata_cache.pkl')
    
    if os.path.exists(cache_path):
        print(f"-> Loading cached clinical metadata from {cache_path}")
        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            return cache_data['df'], cache_data['preprocessor']
        except Exception as e:
            print(f"-> Warning: Cache load failed ({e}), re-processing...")

    df = pd.read_csv(csv_path)
    
    # Extract True Diagnoses (Ground Truth labels) from Supplement file
    if os.path.exists(config.TRAIN_SUPPLEMENT_CSV):
        sup_df = pd.read_csv(config.TRAIN_SUPPLEMENT_CSV)
        if 'diagnosis_full' in sup_df.columns:
            df = pd.merge(df, sup_df[['isic_id', 'diagnosis_full']], on='isic_id', how='left')
            
            # Create Binary Target: 1 for Malignant, 0 for Benign
            def make_target(text):
                if pd.isna(text): return 0
                t = str(text).lower()
                malignants = ['melanoma', 'basal cell', 'squamous cell']
                if any(m in t for m in malignants):
                    return 1
                return 0
            df['target'] = df['diagnosis_full'].apply(make_target)
    
    # Basic fillna for potential columns
    if 'age_approx' in df.columns:
        df['age_approx'] = df['age_approx'].fillna(df['age_approx'].median())
    if 'sex' in df.columns:
        df['sex'] = df['sex'].fillna('unknown')
    if 'anatom_site_general' in df.columns:
        df['anatom_site_general'] = df['anatom_site_general'].fillna('unknown')
    if 'fitzpatrick_scale' in df.columns:
        df['fitzpatrick_scale'] = df['fitzpatrick_scale'].fillna('unknown')
        
    numerical_cols = [c for c in ['age_approx'] if c in df.columns]
    categorical_cols = [c for c in ['sex', 'anatom_site_general', 'fitzpatrick_scale'] if c in df.columns]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', MinMaxScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )
    
    encoded_features = preprocessor.fit_transform(df)
    
    # Store processed features back into the dataframe as lists for easy access
    df['clinical_features'] = list(encoded_features)
    
    # Save to Cache
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump({'df': df, 'preprocessor': preprocessor}, f)
        print(f"-> Metadata cache successfully saved to {cache_path}")
    except Exception as e:
        print(f"-> Warning: Could not save metadata cache: {e}")
        
    return df, preprocessor


def get_dataloaders():
    """
    Creates and returns the training and validation DataLoader objects.
    Splits the data 80/20.
    """
    df, preprocessor = prepare_dataframes(TRAIN_METADATA_CSV)
    
    stratify_col = None
    if 'target_encoded' in df.columns:
        stratify_col = df['target_encoded']
    elif 'target' in df.columns:
        stratify_col = df['target']
        
    train_df, val_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=stratify_col
    )
    
    train_dataset = MILK10kDataset(train_df, TRAIN_IMAGES_DIR, get_train_transforms())
    val_dataset = MILK10kDataset(val_df, TRAIN_IMAGES_DIR, get_val_transforms())
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=PERSISTENT_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=PERSISTENT_WORKERS)
    
    return train_loader, val_loader, preprocessor
