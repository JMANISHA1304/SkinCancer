import os
import pandas as pd
from PIL import Image
import concurrent.futures

# Configuration
RAW_IMG_DIR = r"d:\Sem04\thesis_project\data\raw\MILK10k_Training_Input"
METADATA_CSV = r"d:\Sem04\thesis_project\data\raw\MILK10k_Training_Metadata.csv"
OUTPUT_DIR = r"d:\Sem04\thesis_project\data\processed\resized_images"
TARGET_SIZE = (224, 224)

def process_image(row):
    lesion_id = str(row['lesion_id'])
    isic_id = str(row['isic_id'])
    img_name = isic_id + '.jpg'
    
    raw_path = os.path.join(RAW_IMG_DIR, lesion_id, img_name)
    out_path = os.path.join(OUTPUT_DIR, img_name)
    
    if os.path.exists(out_path):
        return True # Already processed
        
    try:
        # Load, Resize, Save
        with Image.open(raw_path) as img:
            img = img.convert('RGB')
            # High quality Lanczos resampling to preserve lesion features
            img = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            img.save(out_path, format='JPEG', quality=95)
        return True
    except Exception as e:
        # If missing or corrupted, return False
        return False

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(METADATA_CSV)
    
    print(f"Starting resizing of {len(df)} images to {TARGET_SIZE}...")
    print(f"Source: {RAW_IMG_DIR}")
    print(f"Destination: {OUTPUT_DIR}")
    
    rows = [row for _, row in df.iterrows()]
    success_count = 0
    fail_count = 0
    
    # Using ProcessPoolExecutor for maximum speed across all CPU cores
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = list(executor.map(process_image, rows, chunksize=100))
        
    for res in results:
        if res:
            success_count += 1
        else:
            fail_count += 1
            
    print(f"\nDone! Successfully saved {success_count} pre-resized images to {OUTPUT_DIR}.")
    if fail_count > 0:
        print(f"Failed to process {fail_count} images (likely missing files).")

if __name__ == '__main__':
    main()
