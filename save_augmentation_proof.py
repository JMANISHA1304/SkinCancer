import os
import torch
from torchvision.transforms import v2
from PIL import Image

# Configuration
INPUT_IMAGE_DIR = r"d:\Sem04\thesis_project\data\processed\resized_images"
OUTPUT_DIR = r"d:\Sem04\thesis_project\data\processed\augmentation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Replicating our exact training augmentations visually
# (We omit normalization so the output JPEGs look normal to the human eye, not dark/distorted)
visual_augmentation = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
    v2.RandomRotation(degrees=90),
    v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
])

def main():
    print("Finding an image to augment...")
    # Pick the first image found
    image_files = [f for f in os.listdir(INPUT_IMAGE_DIR) if f.endswith('.jpg')]
    if not image_files:
        print("No images found in resized_images!")
        return
        
    sample_img_name = image_files[0]
    img_path = os.path.join(INPUT_IMAGE_DIR, sample_img_name)
    
    # Load Image
    original_img = Image.open(img_path).convert('RGB')
    
    # Save original
    original_save = os.path.join(OUTPUT_DIR, f"0_original_{sample_img_name}")
    original_img.save(original_save)
    print(f"-> Saved clear ORIGINAL Image: {original_save}")
    
    # Generate 8 uniquely augmented outputs
    for i in range(1, 9):
        aug_img = visual_augmentation(original_img)
        save_path = os.path.join(OUTPUT_DIR, f"{i}_augmented_{sample_img_name}")
        aug_img.save(save_path)
        print(f"-> Saved AUGMENTED Version {i}: {save_path}")
        
    print("\n[SUCCESS] Generated 8 beautiful augmented proof images successfully!")

if __name__ == '__main__':
    main()
