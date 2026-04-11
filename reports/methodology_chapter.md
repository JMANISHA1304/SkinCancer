# Chapter 3: Methodology

This section outlines the comprehensive methodology employed for developing the Hybrid Skin Cancer Detection System. It details the dataset utilized, the data preprocessing pipeline, the proposed hybrid neural network architecture, the training protocols, and the deployment strategy.

## 3.1 Dataset Selection and Preprocessing

The primary dataset used for this research is the **MILK10k (ISIC 2025)** dataset. It consists of 10,480 high-quality JPEG dermoscopic images representing 5,240 unique lesions. The dataset presents a challenge format where the ground truth for the test set is withheld.

### 3.1.1 Image Preprocessing
To standardize the input for the neural network and accelerate training converge, the following image preprocessing steps were applied:
- **Resizing**: All high-resolution dermoscopic images were uniformly resized to **224 × 224 pixels**.
- **Normalization**: Pixel values were scaled and normalized using standard ImageNet statistics (Mean: `[0.485, 0.456, 0.406]`, Standard Deviation: `[0.229, 0.224, 0.225]`).
- **Data Augmentation**: To mitigate overfitting and improve the generalization capability of the model on unseen diagnostic scenarios, spatial and color augmentations were applied. These included random crop, horizontal and vertical flips, random rotation (±15°), and color jittering.

### 3.1.2 Clinical Metadata Structuring
The dataset provides rich clinical metadata alongside images, which provides vital diagnostic context. The metadata was encoded before feeding into the network:
- **Categorical Variables**: Biological sex, lesion location, and skin type were transformed using one-hot encoding.
- **Continuous Variables**: Patient age was scaled using Min-Max normalization to standard neural network operating ranges (0 to 1).

## 3.2 Proposed Hybrid Network Architecture

A novel multimodal architecture was designed to leverage both image data and structured clinical metadata. It consists of three primary encoding components.

### 3.2.1 Convolutional Neural Network Backbone (ConvNeXt-V2)
**ConvNeXt-V2** was selected as the CNN component to extract local, grid-based texture and border characteristics from the lesion. By utilizing the `timm` library, a model pre-trained on ImageNet was loaded. The final classification head was removed, allowing the network to output a raw dense feature vector representing the localized morphological features of the skin condition.

### 3.2.2 Vision Transformer Backbone (Swin-V2)
While CNNs excel at local feature extraction, they often struggle with long-range dependencies across the image. **Swin-V2 (Shifted Window Transformer)** was integrated to capture the global spatial context and long-range dependencies of the lesion structure. Similar to ConvNeXt, it outputs a flattened feature embedding representing the global context.

### 3.2.3 Clinical Metadata Encoder (MLP)
To contextualize the visual finding, clinical data (age, sex, location, skin type) is fed into a 2-layer **Multilayer Perceptron (MLP)**.
- **Architecture**: Features pass through layers of size 64 and 128, utilizing *Batch Normalization* to stabilize activations, *ReLU* for non-linearity, and *Dropout (p=0.3)* for regularization.
- **Output**: This network distills raw patient data into a 128-dimensional latent clinical embedding.

## 3.3 Attention-Based Multimodal Fusion

Simple concatenation of multimodal features can lead to suboptimal performance if one modality dominates. An **Attention-based Fusion Layer** was implemented to dynamically weight the importance of each modality (CNN, ViT, and Clinical).
1. **Projection**: Outputs from the ConvNeXt-V2, Swin-V2, and MLP are individually projected into a uniform 256-dimensional space.
2. **Attention Mechanism**: The projected vectors are concatenated to form a $256 \times 3$ matrix. A dynamic mathematical attention layer computes three unique weights representing the importance of each modality for the *specific patient case currently being analyzed*.
3. **Fusion**: A weighted summation of the three embeddings is calculated based on the attention scores.
4. **Classification Head**: The fused vector is passed through fully connected layers ($256 \rightarrow 64 \rightarrow \text{num\_classes}$), returning the final diagnostic logits.

## 3.4 Training Protocol and Optimization Strategy

The training process was staged and optimized to handle severe class imbalances inherent to medical datasets.

- **Objective Function**: To address class imbalance, a weighted loss function (`BCEWithLogitsLoss` utilizing calculated class weights/pos_weights) was employed. This penalizes the model harder for missing rare pathology classes.
- **Two-Stage Fine-Tuning Strategy**:
  1. **Stage 1 (Image-Only)**: The model is trained for 30 epochs prioritizing the visual feature extractors. The optimizer used was AdamW (Learning Rate: 1e-4), paired with a Cosine Annealing Learning Rate Scheduler and early stopping (patience of 5 epochs) to prevent overfitting.
  2. **Stage 2 (Multimodal Fine-Tuning)**: Clinical metadata is introduced. For the first 5 epochs, the CNN and ViT backbones are frozen to allow the new MLP and Fusion layers to calibrate. Subsequently, all layers are unfrozen and trained with a reduced learning rate (LR=1e-5) for an additional 15 epochs.
- **Hardware Acceleration**: The system leverages dynamic device assignment, defaulting to NVIDIA CUDA GPU acceleration when available via PyTorch.

## 3.5 Evaluation Strategy

To stringently evaluate the model's predictive capabilities across imbalanced classes, standard accuracy was insufficient. The following metrics were utilized via `scikit-learn`:
- **Receiver Operating Characteristic (ROC)** and Area Under Curve (AUC).
- **Precision-Recall (PR) Curve** (crucial for imbalanced datasets).
- **Matthews Correlation Coefficient (MCC)** and **Cohen’s Kappa** for reliability.
- **Balanced Accuracy, Specificity, and F1-Score**.
Comprehensive visualizations including Confusion Matrices and distributions were generated to evaluate diagnostic capability.

## 3.6 Full-Stack System Integration and Deployment

To transition the research model into a functional medical tool, a full-stack architecture was formulated.
- **Backend**: Built using asynchronous **FastAPI**, handling the model inference engine via a `POST /predict` form upload, exposing the exported model through REST endpoints.
- **Frontend**: A custom **React.js + Next.js 14** application styled with Tailwind CSS provided an intuitive user interface. It maps the server predictions to charting displays for transparent result delivery.
- **Deployment Strategy**: The system targets seamless deployment involving Docker containerization, allowing standalone cloud capabilities on Vercel and Hugging Face services.
