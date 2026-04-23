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
import random

# Mocking the model to save RAM
class MockModel:
    def __call__(self, img, clinical, return_attention=False):
        # Return random logits and attention weights
        logits = torch.tensor([[random.uniform(-1, 1)]])
        attn_weights = torch.tensor([[0.4, 0.4, 0.2]])
        if return_attention:
            return logits, attn_weights
        return logits
    
    def to(self, device): return self
    def eval(self): pass

from src.transforms import get_val_transforms
from src.config import BASE_DIR

app = FastAPI(
    title="Skin Cancer Detection API (LITE)",
    description="Hybrid CNN-Transformer Multimodal Fusion for Skin Cancer Diagnosis (MOCKED FOR RAM)",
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
device = torch.device("cpu")
TRANSFORMS = get_val_transforms()

@app.on_event("startup")
async def load_resources():
    global model, preprocessor
    
    # 1. Load Clinical Preprocessor (ColumnTransformer)
    cache_path = os.path.join(BASE_DIR, "data", "processed", "metadata_cache.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cache_data = pickle.load(f)
            preprocessor = cache_data["preprocessor"]
    
    # 2. Initialize Mock Model
    model = MockModel()
    print("-> LITE MODE: Mock model initialized to save RAM")

@app.get("/")
def read_root():
    return {
        "message": "Skin Cancer Detection API is LIVE (LITE MODE)",
        "documentation": "/docs",
        "endpoints": ["/predict", "/health", "/classes"]
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "device": "cpu (lite)"}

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
        # Mock result logic
        prob = random.uniform(0, 1)
        weights = [0.33, 0.33, 0.34]
        
        THRESHOLD = 0.46
        prediction = "Malignant" if prob > THRESHOLD else "Benign"
        
        return {
            "isic_id": image.filename,
            "prediction": prediction,
            "confidence": round(prob * 100, 2) if prediction == "Malignant" else round((1 - prob) * 100, 2),
            "raw_probability": round(prob, 4),
            "explainability": {
                "texture_cnn_weight": 33.3,
                "context_vit_weight": 33.3,
                "clinical_metadata_weight": 33.4,
                "summary": "Mock summary for lite mode."
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
