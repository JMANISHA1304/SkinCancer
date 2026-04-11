# Project Architecture & Flow Diagrams

This document contains the visual architecture for the Hybrid Skin Cancer Detection System (ConvNeXt-V2 + Swin-V2).

## 1. System Architecture (End-to-End)
This diagram shows the relationship between the Next.js Frontend, FastAPI Backend, and the PyTorch Model.

```mermaid
graph TD
    subgraph "Frontend (Next.js 14)"
        UI["User Interface (React)"]
        Upload["Image & Metadata Form"]
        XAI["XAI Results (Recharts)"]
    end

    subgraph "Backend (FastAPI)"
        API["REST API Endpoint (/predict)"]
        Pre["Preprocessing Pipeline"]
        Store["Metadata Cache (.pkl)"]
    end

    subgraph "AI Model (PyTorch)"
        Hybrid["HybridSkinCancerModel"]
        Conv["ConvNeXt-V2 (CNN)"]
        Swin["Swin-V2 (Transformer)"]
        MLP["Clinical Metadata MLP"]
        Fusion["Attention Fusion Layer"]
    end

    UI -->|Image & Data| API
    API --> Pre
    Pre -->|Encoded Features| Hybrid
    Hybrid --> Conv
    Hybrid --> Swin
    Hybrid --> MLP
    Conv & Swin & MLP --> Fusion
    Fusion -->|Prediction + XAI Weights| API
    API -->|JSON Results| XAI
```

---

## 2. Hybrid Model Flow (Neural Architecture)
This describes the internal data flow of the multimodal fusion model.

```mermaid
flowchart LR
    subgraph "Input Layer"
        Img["Dermoscopic Image (224x224)"]
        Meta["Clinical Attributes (Age, Sex, Site)"]
    end

    subgraph "Feature Extraction Pillars"
        CNN["<b>ConvNeXt-V2 Backbone</b><br/>(Local Texture Extraction)"]
        ViT["<b>Swin Transformer V2</b><br/>(Global Spatial Context)"]
        CLIN["<b>Metadata MLP</b><br/>(Clinical Context Encoding)"]
    end

    subgraph "Dynamic Fusion"
        Proj["Dimension Projection (256-dim)"]
        Attn["<b>Attention Weighting</b><br/>(Softmax Weighted Fusion)"]
    end

    subgraph "Output Stage"
        Drop["Multi-Sample Dropout"]
        Head["Final Logits"]
        Soft["Diagnosis Probability"]
    end

    Img --> CNN
    Img --> ViT
    Meta --> CLIN
    CNN & ViT & CLIN --> Proj
    Proj --> Attn
    Attn --> Drop
    Drop --> Head
    Head --> Soft
```

---

## 3. Real-Time Inference Sequence
This tracks the sequence of events from a user upload to the generated diagnosis.

```mermaid
sequenceDiagram
    participant U as User (Frontend)
    participant B as Backend (FastAPI)
    participant M as Model (PyTorch)

    U->>B: POST /predict (Image + Metadata)
    B->>B: Preprocess Image (Resizing/Normalization)
    B->>B: Encode Metadata (One-Hot / Scaling)
    B->>M: Forward Pass (Hybrid Ingestion)
    M->>M: Concurrent CNN & Transformer Scanning
    M->>M: Dynamic Attention Weight Calculation
    M-->>B: Class: Malignant | Prob: 0.92 | XAI Weights: [30, 60, 10]
    B-->>U: JSON response with Diagnosis & Explainability
    U->>U: Update Recharts (XAI Breakdown Display)
```
