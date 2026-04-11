import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from PIL import Image
import io
import os
import pickle
import pandas as pd
import numpy as np

from src.model import HybridSkinCancerModel
from src.transforms import get_val_transforms
from src.config import BASE_DIR

app = FastAPI(
    title="Skin Cancer Detection API",
    description="Hybrid CNN-Transformer Multimodal Fusion for Skin Cancer Diagnosis",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessor
model = None
preprocessor = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORMS = get_val_transforms()

@app.on_event("startup")
async def load_resources():
    global model, preprocessor
    
    # 1. Load Clinical Preprocessor (ColumnTransformer)
    cache_path = os.path.join(BASE_DIR, "data", "processed", "metadata_cache.pkl")
    if not os.path.exists(cache_path):
        raise RuntimeError(f"Metadata cache not found at {cache_path}. Please run training first.")
    
    with open(cache_path, "rb") as f:
        cache_data = pickle.load(f)
        preprocessor = cache_data["preprocessor"]
    
    # 2. Initialize Model
    num_clinical_features = len(preprocessor.get_feature_names_out())
    model = HybridSkinCancerModel(num_clinical_features=num_clinical_features, num_classes=1)
    
    # 3. Load Weights
    model_path = os.path.join(BASE_DIR, "models", "hybrid_model_best.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"-> Model weights loaded from {model_path}")
    else:
        print(f"-> WARNING: Weights not found at {model_path}. Using uninitialized model.")
        
    model.to(device)
    model.eval()

@app.get("/")
def read_root():
    return {
        "message": "Skin Cancer Detection API is LIVE",
        "documentation": "/docs",
        "endpoints": ["/predict", "/health", "/classes"]
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "device": str(device)}

@app.get("/classes")
def get_classes():
    return ["Benign", "Malignant"]

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    age: float = Form(None),
    sex: str = Form("unknown"),
    location: str = Form("unknown"),
    skin_type: str = Form("unknown")
):
    try:
        # 1. Preprocess Image
        img_bytes = await image.read()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_tensor = TRANSFORMS(pil_img).unsqueeze(0).to(device)
        
        # 2. Preprocess Clinical Data
        # Map input names to the ones used in training
        clinical_dict = {
            "age_approx": age if age is not None else 45.0, # Median fallback
            "sex": sex.lower(),
            "anatom_site_general": location.lower(),
            "fitzpatrick_scale": skin_type.lower()
        }
        clinical_df = pd.DataFrame([clinical_dict])
        
        # Transform using the cached scikit-learn preprocessor
        clinical_encoded = preprocessor.transform(clinical_df)
        clinical_tensor = torch.tensor(clinical_encoded, dtype=torch.float32).to(device)
        
        # 3. Inference with Explainability (XAI)
        with torch.no_grad():
            logits, attn_weights = model(img_tensor, clinical_tensor, return_attention=True)
            prob = torch.sigmoid(logits).item()
            
            # Extract weights for explainability
            # attn_weights shape is [B, 3] -> (CNN, ViT, Clinical)
            weights = attn_weights[0].cpu().numpy()
            texture_importance = float(weights[0])
            context_importance = float(weights[1])
            clinical_importance = float(weights[2])
            
        # 4. Result Formatting
        # Based on optimized threshold from Stage 3 (typically around 0.46)
        THRESHOLD = 0.46
        prediction = "Malignant" if prob > THRESHOLD else "Benign"
        
        return {
            "isic_id": image.filename,
            "prediction": prediction,
            "confidence": round(prob * 100, 2) if prediction == "Malignant" else round((1 - prob) * 100, 2),
            "raw_probability": round(prob, 4),
            "explainability": {
                "texture_cnn_weight": round(texture_importance * 100, 1),
                "context_vit_weight": round(context_importance * 100, 1),
                "clinical_metadata_weight": round(clinical_importance * 100, 1),
                "summary": f"The model relied {max(weights)*100:.0f}% on " + 
                           (["visual texture", "global context", "clinical metadata"][np.argmax(weights)])
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
