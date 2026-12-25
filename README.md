# Skin Cancer Classification (HAM10000) using Transfer Learning

A deep learning project that classifies skin lesion images into 7 diagnostic categories using **MobileNetV2** transfer learning and fine-tuning on the **HAM10000** dataset.

## Dataset
- **Source:** [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) (Kaggle)
- **Total Images:** 10,015 dermatoscopic images
- **Classes (7):**
  - `akiec`: Actinic keratoses and intraepithelial carcinoma
  - `bcc`: Basal cell carcinoma
  - `bkl`: Benign keratosis-like lesions
  - `df`: Dermatofibroma
  - `mel`: Melanoma
  - `nv`: Melanocytic nevi
  - `vasc`: Vascular lesions

## Methodology
1. **Data Splitting:** Used `GroupShuffleSplit` (80% train / 20% validation) grouped by `lesion_id` to prevent data leakage between training and validation sets.
2. **Preprocessing & Augmentation:**
   - Resized images to `224 x 224` and applied MobileNetV2 `preprocess_input`.
   - Applied real-time augmentation: `RandomFlip` (horizontal & vertical), `RandomRotation(0.2)`, and `RandomZoom(0.15)`.
3. **Class Imbalance Handling:** Computed balanced class weights using `sklearn.utils.class_weight`.
4. **Model Architecture:**
   - Base Model: **MobileNetV2** (pre-trained on ImageNet, `include_top=False`)
   - Head: `GlobalAveragePooling2D` -> `Dropout(0.3)` -> `Dense(7, activation='softmax')`
5. **Two-Stage Training:**
   - **Stage 1 (Feature Extraction):** Frozen base model, trained for 10 epochs with Adam (`lr=1e-3`).
   - **Stage 2 (Fine-Tuning):** Unfroze the last 30 layers of MobileNetV2, trained for 8 epochs with Adam (`lr=1e-5`).

## Results
Evaluated on the validation set (`2,024` images):

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| akiec | 0.36 | 0.42 | 0.39 | 67 |
| bcc | 0.36 | 0.74 | 0.48 | 90 |
| bkl | 0.46 | 0.51 | 0.48 | 243 |
| df | 0.08 | 0.50 | 0.14 | 18 |
| mel | 0.39 | 0.57 | 0.46 | 236 |
| nv | 0.94 | 0.67 | 0.78 | 1336 |
| vasc | 0.37 | 0.88 | 0.52 | 34 |
| **Accuracy** | | | **0.64** | **2024** |
| **Macro Avg** | 0.42 | 0.61 | 0.47 | 2024 |
| **Weighted Avg** | 0.76 | 0.64 | 0.67 | 2024 |

## Visuals

### Sample Images
![Sample Images](slide12_samples.png)

### Data Augmentation Comparison
![Data Augmentation](slide16_augmentation.png)

## How to Run
1. Open `Transfer_Learning.ipynb` in **Google Colab**.
2. Select a GPU runtime (`T4 GPU`).
3. Upload your `kaggle.json` API token when prompted in the first cell to download the dataset.
4. Run all cells sequentially.

## Tech Stack
- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas & NumPy
- Matplotlib & Seaborn

> **Note:** The raw dataset (`~5.20 GB`) and saved model weights (`ham10000_transfer_learning.keras`) are excluded from this repository due to GitHub file size limits.
