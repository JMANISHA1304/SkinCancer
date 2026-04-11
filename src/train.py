import os
import sys
# Ensure Python natively maps the root thesis directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from src.dataset import get_dataloaders
from src.model import HybridSkinCancerModel
from src.config import BASE_DIR
import torch.cuda.amp as amp

class FocalLoss(nn.Module):
    """
    Focal Loss for Dense Object Detection / Imbalanced Classification.
    Focuses on 'hard' misclassified samples to break accuracy plateaus.
    """
    def __init__(self, alpha=0.5, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

def train_model():
    print("Loading datasets and extracting clinical features...")
    train_loader, val_loader, preprocessor = get_dataloaders()
    
    # Count the dynamic number of clinical features after One-Hot Encoding
    num_clinical_features = len(preprocessor.get_feature_names_out())
    print(f"-> Total clinical features extracted: {num_clinical_features}")
    
    # Setup Device (Will automatically use NVIDIA GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> System initializing on Device: {device}")
    
    # Instantiate the massive Hybrid CNN-ViT Architecture
    model = HybridSkinCancerModel(num_clinical_features=num_clinical_features, num_classes=1).to(device)
    
    # Checkpoint Loading / Resuming Logic
    save_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, "hybrid_model_best.pth")
    
    if os.path.exists(checkpoint_path):
        print(f"-> Loading existing checkpoint: {checkpoint_path}")
        try:
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            print("-> Checkpoint loaded successfully! Training starts from improved baseline.")
        except Exception as e:
            print(f"-> Warning: Could not load checkpoint due to mismatch or error: {e}")
    
    # ------------------- STAGE 2: DIFFERENTIAL FINE-TUNING -------------------
    # This stage uses very small, separate learning rates for backbones vs. fusion head
    criterion = FocalLoss(alpha=0.5, gamma=2.0)
    
    # Identify parameter groups
    backbone_params = list(model.cnn_backbone.parameters()) + list(model.vit_backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n]

    # Differential Optimizer
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-6}, # Preserve visual features
        {'params': head_params, 'lr': 1e-5}      # Refine decision logic
    ], weight_decay=5e-2) # Higher weight decay to prevent overfitting in Stage 2
    
    steps_per_epoch = len(train_loader)
    EPOCHS = 15 # Stage 2 is a shorter refinement
    
    # OneCycleLR with differential max_lrs
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, 
                                              max_lr=[5e-6, 5e-5], 
                                              steps_per_epoch=steps_per_epoch, 
                                              epochs=EPOCHS)
    
    # Automatic Mixed Precision (AMP) for 4GB GPU efficiency
    scaler = torch.amp.GradScaler('cuda')
    accumulation_steps = 4 # Effective Batch Size = 8 * 4 = 32
    best_val_auc = 0.0
    
    save_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*50)
    print(f"Commencing Stage 2 Refinement ({EPOCHS} Epochs @ 256px)")
    print("="*50)

    for epoch in range(EPOCHS):
        # ------------------- TRAINING PHASE -------------------
        model.train()
        train_loss = 0.0
        all_train_targets = []
        all_train_preds = []
        
        for batch_idx, (images, clinical, targets) in enumerate(train_loader):
            images = images.to(device)
            clinical = clinical.to(device)
            targets = targets.to(device).float().unsqueeze(1)
            
            # Use Automatic Mixed Precision (AMP) for VRAM efficiency
            with torch.amp.autocast('cuda'):
                logits = model(images, clinical)
                loss = criterion(logits, targets)
                # Scale loss for gradient accumulation
                loss = loss / accumulation_steps
            
            # Gradient Scaling for FP16
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step() # Step scheduler per batch for OneCycleLR
            
            train_loss += loss.item() * accumulation_steps
            
            probs = torch.sigmoid(logits)
            all_train_targets.extend(targets.cpu().numpy())
            # Important to detach to avoid memory leak
            all_train_preds.extend(probs.detach().cpu().numpy())
            
            if batch_idx % 20 == 0:
                batch_preds = (probs > 0.5).float()
                batch_acc = (batch_preds == targets).float().mean().item() * 100
                print(f"  Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx}/{len(train_loader)}] Train Loss: {loss.item():.4f} | Batch Acc: {batch_acc:.2f}%")
                
        avg_train_loss = train_loss / len(train_loader)
        
        try:
            train_auc = roc_auc_score(all_train_targets, all_train_preds)
        except ValueError:
            train_auc = 0.0
            
        train_preds_binary = [1 if p > 0.5 else 0 for p in all_train_preds]
        train_acc = accuracy_score(all_train_targets, train_preds_binary)
        train_f1 = f1_score(all_train_targets, train_preds_binary, zero_division=0)
        
        # ------------------- VALIDATION PHASE -------------------
        model.eval()
        val_loss = 0.0
        all_targets = []
        all_preds = []
        
        with torch.no_grad():
            for images, clinical, targets in val_loader:
                images = images.to(device)
                clinical = clinical.to(device)
                targets = targets.to(device).float().unsqueeze(1)
                
                logits = model(images, clinical)
                loss = criterion(logits, targets)
                val_loss += loss.item()
                
                # Sigmoid converts raw logits into 0.0 -> 1.0 percentage probabilities
                probs = torch.sigmoid(logits)
                all_targets.extend(targets.cpu().numpy())
                all_preds.extend(probs.cpu().numpy())
                
        avg_val_loss = val_loss / len(val_loader)
        
        # ------------------- METRICS CALCULATION -------------------
        # AUC is the most important metric because the dataset is imbalanced
        val_auc = roc_auc_score(all_targets, all_preds)
        val_preds_binary = [1 if p > 0.5 else 0 for p in all_preds]
        val_acc = accuracy_score(all_targets, val_preds_binary)
        val_f1 = f1_score(all_targets, val_preds_binary, zero_division=0)
        
        print(f"\n=> EPOCH {epoch+1} REPORT:")
        print(f"Train Loss: {avg_train_loss:.4f} | Train AUC: {train_auc:.4f} | Train Acc: {train_acc*100:.2f}% | Train F1: {train_f1:.4f}")
        print(f"Val Loss:   {avg_val_loss:.4f} | Val AUC:   {val_auc:.4f} | Val Acc:   {val_acc*100:.2f}% | Val F1:   {val_f1:.4f}")
        
        # ------------------- MODEL CHECKPOINTING -------------------
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            save_path = os.path.join(save_dir, "hybrid_model_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"[STAR] Network improved! Best model safely saved to /models/hybrid_model_best.pth")
            
        print("-" * 60)
        
    print("\n[SUCCESS] Custom Architecture Training Phase strictly completed!")
    print(f"Highest Validation AUC Scored: {best_val_auc:.4f}")

if __name__ == '__main__':
    train_model()
