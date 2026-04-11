import time
import torch
from src.dataset import get_dataloaders
from src.model import HybridSkinCancerModel

def profile_training():
    print("Initiating profiler...")
    start_time = time.time()
    train_loader, val_loader, preprocessor = get_dataloaders()
    print(f"DataLoaders created in {time.time() - start_time:.2f}s")
    
    num_clinical_features = len(preprocessor.get_feature_names_out())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    model = HybridSkinCancerModel(num_clinical_features=num_clinical_features, num_classes=1).to(device)
    print(f"Model moved to device in {time.time() - start_time:.2f}s total")
    
    # Check one batch speed
    data_start = time.time()
    images, clinical, targets = next(iter(train_loader))
    print(f"First batch loaded in {time.time() - data_start:.2f}s")
    
    images = images.to(device)
    clinical = clinical.to(device)
    targets = targets.to(device).float().unsqueeze(1)
    
    forward_start = time.time()
    logits = model(images, clinical)
    print(f"Forward pass completed in {time.time() - forward_start:.2f}s")
    
    loss_start = time.time()
    loss = torch.nn.BCEWithLogitsLoss()(logits, targets)
    loss.backward()
    print(f"Backward pass completed in {time.time() - loss_start:.2f}s")

if __name__ == '__main__':
    profile_training()
