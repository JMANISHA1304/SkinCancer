import torch
import torch.nn as nn
import timm

class HybridSkinCancerModel(nn.Module):
    """
    State-of-the-Art Hybrid Multimodal Model for Skin Cancer Detection.
    Combines a Convolutional Network (ConvNeXt-V2), a Hierarchical Vision Transformer (Swin-V2),
    and a Clinical Multi-Layer Perceptron (MLP) using a dynamic Attention Fusion mechanism.
    """
    def __init__(self, num_clinical_features, num_classes=1, dropout_rate=0.3):
        super(HybridSkinCancerModel, self).__init__()
        
        # 1. CNN Backbone: ConvNeXt V2 Tiny (2023 Local texture features)
        self.cnn_backbone = timm.create_model('convnextv2_tiny', pretrained=True, num_classes=0)
        self.cnn_dim = self.cnn_backbone.num_features # 768
        
        # 2. Vision Transformer: Swin Transformer V2 Tiny (Hierarchical global features)
        # We use window7_224 to natively match our preprocessed image dimension dynamically
        self.vit_backbone = timm.create_model('swinv2_cr_tiny_ns_224', pretrained=True, num_classes=0)
        self.vit_dim = self.vit_backbone.num_features # 768
        
        # 3. Clinical Data MLP (Patient metadata encoding)
        self.clinical_mlp = nn.Sequential(
            nn.Linear(num_clinical_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        self.clinical_dim = 128
        
        # Projection heads: Bring all 3 unique embeddings into the exact same dimensionality (256)
        self.fusion_dim = 256
        self.cnn_proj = nn.Linear(self.cnn_dim, self.fusion_dim)
        self.vit_proj = nn.Linear(self.vit_dim, self.fusion_dim)
        self.clinical_proj = nn.Linear(self.clinical_dim, self.fusion_dim)
        
        # 4. Attention Fusion Layer
        self.attention = nn.Sequential(
            nn.Linear(self.fusion_dim * 3, 128),
            nn.Tanh(),
            nn.Linear(128, 3), # Output precisely 3 weights
            nn.Softmax(dim=1)  # Ensure weights sum to exactly 1.0 (100%)
        )
        
        # 5. Optimized Classifier Head with Multi-Sample Dropout
        self.dropout_samples = 5
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(self.fusion_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, images, clinical_data, return_attention=False):
        # A. Extract unique features concurrently
        cnn_features = self.cnn_backbone(images)           
        vit_features = self.vit_backbone(images)           
        clinical_features = self.clinical_mlp(clinical_data) 
        
        # B. Project to equal dimensions
        cnn_proj = self.cnn_proj(cnn_features)             # [B, 256]
        vit_proj = self.vit_proj(vit_features)             # [B, 256]
        clin_proj = self.clinical_proj(clinical_features)  # [B, 256]
        
        # C. Compute Attention Weights dynamically per-patient
        concat_features = torch.cat((cnn_proj, vit_proj, clin_proj), dim=1) 
        attn_weights = self.attention(concat_features)                      # [B, 3]
        
        # D. Apply Attention Weights to the projections
        fused_features = (cnn_proj * attn_weights[:, 0].unsqueeze(1) + 
                          vit_proj * attn_weights[:, 1].unsqueeze(1) + 
                          clin_proj * attn_weights[:, 2].unsqueeze(1))      # [B, 256]
        
        # E. Multi-Sample Dropout Prediction (Diagnostic Voting)
        # Prevents the model from becoming over-confident on majority classes
        logits = 0
        for _ in range(self.dropout_samples):
            x = self.dropout(fused_features)
            x = self.relu(self.fc1(x))
            logits += self.fc2(x)
        logits /= self.dropout_samples
        
        if return_attention:
            return logits, attn_weights
            
        return logits