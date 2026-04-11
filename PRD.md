# Product Requirements Document (PRD)
## Hybrid CNN–Vision Transformer for Skin Cancer Detection

### Overview
A full-stack skin cancer detection system combining ConvNeXt-V2 (CNN) and Swin-V2 (Vision Transformer) with an attention-based multimodal fusion mechanism. Trained on the MILK10k (ISIC 2025) dataset. Deployed as a FastAPI backend + React/Next.js frontend web application.

### Tech Stack
- **ML Framework:** Python, PyTorch, timm
- **Backend:** FastAPI
- **Frontend:** React + Next.js 14 + Tailwind CSS + Recharts
- **Deployment:** Hugging Face Spaces (backend), Vercel (frontend), Docker support
- **Model Export:** ONNX

### Dataset — MILK10k (ISIC 2025)
- 10,480 JPEG dermoscopic images across 5,240 unique lesions
- Structured clinical metadata: age, biological sex, lesion location, skin type
- Files: Training images (314 MB), training metadata (2 MB), supplemental metadata (549 KB), ground truth labels (287 KB), test images (30 MB), test metadata (217 KB)
- Test ground truth is withheld (challenge format)
- Train/validation split: 80% / 20%

### Model Architecture
**Component 1 — CNN Backbone (ConvNeXt-V2)**
- Library: timm, Pretrained: ImageNet, Output: feature vector (local texture + border), head removed.

**Component 2 — Vision Transformer (Swin-V2)**
- Library: timm, Pretrained: ImageNet, Output: feature embedding (global context).

**Component 3 — Clinical Metadata Encoder (MLP)**
- Input: age (normalized), sex (one-hot), lesion location (one-hot), skin type (one-hot)
- Architecture: 2-layer MLP (64, 128) with BatchNorm, ReLU, dropout=0.3
- Output: 128-dim clinical embedding

**Component 4 — Attention-Based Fusion Layer**
- Projection: CNN, ViT, and Clinical embeddings projected to 256-dim each
- Attention: Concatenated features (256*3) fed to dynamic attention network to compute 3 weights
- Fusion: Weighted sum of the 3 embeddings based on attention weights
- Final classifier: FC layers 256 → 64 → num_classes, ReLU, dropout

### Preprocessing Pipeline
- Resize images to 224×224
- Normalize using ImageNet stats: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Augmentation: random horizontal/vertical flips, rotation ±15°, color jitter, random crop
- Metadata: one-hot (categorical), min-max normalization (continuous)

### Training Protocol
**Stage 1 — Image-Only Training (30 epochs)**
- Optimizer: AdamW (LR=1e-4), Batch Size: 32, Loss: class-balanced CrossEntropyLoss, Scheduler: CosineAnnealingLR, early stopping patience=5.

**Stage 2 — Multimodal Fine-Tuning (15 epochs)**
- Load Stage 1 checkpoint, append clinical encoder + fusion layer
- Freeze CNN+ViT for 5 epochs, unfreeze all after with LR=1e-5.

### Evaluation Metrics
MCC, Cohen's Kappa, PR-AUC, Balanced Accuracy, Specificity, F1-Score (via scikit-learn).

### FastAPI Backend
Endpoints: 
- `POST /predict` — multipart form, returns diagnosis JSON
- `GET /health` — health check
- `GET /classes` — list classes

### React Frontend
Pages: 
- **Upload** (dropzone + form)
- **Results** (diagnosis label, confidence percentage, probability bar chart via Recharts)
- **About** (model documentation and medical disclaimer).

### 8-Week Implementation Timeline
- **Week 1:** Environment setup + data loading
- **Week 2:** Model architecture (CNN + ViT + attention fusion)
- **Week 3:** Stage 1 training (image-only)
- **Week 4:** Stage 2 training (multimodal fine-tuning)
- **Week 5:** Evaluation (metrics)
- **Week 6:** FastAPI backend
- **Week 7:** React frontend
- **Week 8:** Deployment (ONNX, Spaces, Vercel, Docker)
