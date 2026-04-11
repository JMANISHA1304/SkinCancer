"""
Configuration settings for the MILK10k dataset and model training.
"""
import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

RAW_IMAGE_DIR = os.path.join(RAW_DATA_DIR, 'MILK10k_Training_Input')
PROCESSED_IMAGE_DIR = os.path.join(PROCESSED_DATA_DIR, 'resized_images')
TRAIN_METADATA_CSV = os.path.join(RAW_DATA_DIR, 'MILK10k_Training_Metadata.csv')
TRAIN_SUPPLEMENT_CSV = os.path.join(RAW_DATA_DIR, "MILK10k_Training_Supplement.csv")
TRAIN_IMAGES_DIR = PROCESSED_IMAGE_DIR

# Model hyperparams
IMAGE_SIZE = 224
BATCH_SIZE = 8
NUM_WORKERS = 4
PERSISTENT_WORKERS = True

# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
