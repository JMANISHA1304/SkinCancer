import os
import torch
import matplotlib.pyplot as plt
import torchvision
import numpy as np
from src.dataset import get_dataloaders
from src.config import IMAGENET_MEAN, IMAGENET_STD

def unnormalize(tensor, mean, std):
    """Reverts the ImageNet normalization so the image can be displayed normally."""
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor

def main():
    print("Loading datasets... This may take a few seconds.")
    try:
        train_loader, val_loader, preprocessor = get_dataloaders()
    except FileNotFoundError as e:
        print(f"\n[ERROR] File missing! Make sure the data is inside data/raw as we discussed.")
        print(f"Details: {e}")
        return
    except Exception as e:
        print(f"\n[ERROR] Something went wrong parsing the dataset:")
        print(f"Details: {e}")
        return

    print("Fetching one batch of training data...")
    try:
        images, clinical_features, labels = next(iter(train_loader))
    except Exception as e:
        print(f"\n[ERROR] Could not fetch batch from DataLoader.")
        print(e)
        return
    
    print("\n" + "="*60)
    print("DATASET PREPROCESSING VERIFICATION - SUCCESS")
    print("="*60)
    print(f"Batch Size (Images)    -> Shape: {list(images.shape)}")
    print(f"Batch Size (Clinical)  -> Shape: {list(clinical_features.shape)}")
    print(f"Batch Size (Labels)    -> Shape: {list(labels.shape)}")
    print("="*60)
    
    # Check if the clinical features have NaN
    if torch.isnan(clinical_features).any():
        print("[WARNING] Found NaN values in clinical features!")
    else:
        print(f"[SUCCESS] Clinical encoding worked perfectly! ({clinical_features.shape[1]} features extracted per patient)")
        
    # Save a preview of the first 8 images
    num_preview = min(8, len(images))
    img_grid = torchvision.utils.make_grid(images[:num_preview], nrow=4, padding=2)
    img_grid = unnormalize(img_grid, IMAGENET_MEAN, IMAGENET_STD)
    
    # Convert PyTorch format (C, H, W) -> Matplotlib format (H, W, C)
    img_np = img_grid.numpy()
    img_np = np.transpose(img_np, (1, 2, 0))
    img_np = np.clip(img_np, 0, 1)  # Clip to valid range just in case
    
    plt.figure(figsize=(15, 8))
    plt.imshow(img_np)
    plt.axis("off")
    plt.title(f"Random Train Batch Preview (Displaying {num_preview} Augmented Images)")
    
    preview_path = "test_batch_preview.png"
    plt.savefig(preview_path, bbox_inches='tight')
    print(f"\n[SUCCESS] A visual preview of the augmentations has been saved at: {preview_path}")
    print("="*60)

if __name__ == "__main__":
    main()
