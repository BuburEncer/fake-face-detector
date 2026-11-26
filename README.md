# AI-generated vs real image classification (Vision Transformer)

Computer Vision final project (UAS): classify AI-generated face images versus real ones with ViT-Base/16, transfer-learned from ImageNet-21k, and compare it against CNN baselines (ResNet-50, EfficientNet-B0).

## Dataset

- Source: [AI Generated Images vs Real Images (140K Real and Fake Faces Dataset)](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
- Structure: `real_vs_fake/train/real` and `real_vs_fake/train/fake`
- Subset used: 7,500 images per class (15,000 total) to keep RAM usage safe
- Labels: `1` = AI-Generated, `0` = Real

## Model architecture

| Parameter           | Value                                |
| ------------------- | ------------------------------------ |
| Model               | ViT-Base/16 (`vit_base_patch16_224`) |
| Pretrained          | ImageNet-21k                         |
| Patch size          | 16×16 (14×14 grid, 196 patches)      |
| Hidden dim          | 768                                  |
| Attention heads     | 12                                   |
| Encoder layers      | 12                                   |
| Classification head | `nn.Linear(768, 2)`                  |

## Data split

| Split | Proportion | Size   |
| ----- | ---------- | ------ |
| Train | 70%        | 10,500 |
| Val   | 10%        | 1,500  |
| Test  | 20%        | 3,000  |

The split is stratified by label. 20% goes to test first, then 12.5% of the remainder goes to validation.

## Preprocessing and augmentation

- Resize to 224×224 (BICUBIC)
- ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- Train augmentation: random horizontal flip, ColorJitter (brightness/contrast/saturation 0.1), random rotation ±10°
- No augmentation for val/test
- `Batch size = 64`

## Hyperparameters

| Setting        | Value                                         |
| -------------- | --------------------------------------------- |
| Optimizer      | AdamW                                         |
| Learning rate  | 4e-5                                          |
| Weight decay   | 0.01                                          |
| Loss           | CrossEntropyLoss with label smoothing 0.1     |
| Scheduler      | CosineAnnealingLR (T_max=25, eta_min=1e-6)    |
| Max epochs     | 25                                            |
| Early stopping | patience=3 (on val_loss)                      |

## Methodology

1. Setup & installation: timm, PyTorch, torchvision, sklearn
2. Dataset extraction: AI and real image paths
3. EDA: class distribution, sample images, resolution analysis
4. Split & preprocessing: stratified split, transforms and augmentation
5. ViT initialization: transfer learning, head replaced with a 2-class layer
6. Training: training loop with cosine annealing and early stopping, best model saved
7. Evaluation: accuracy, precision, recall, F1, AUC-ROC, confusion matrix, ROC curve, sample predictions
8. Baseline comparison: ResNet-50 and EfficientNet-B0 with the same setup
9. Robustness testing: JPEG compression (Q=90..10), resolution changes (192..64), Gaussian noise (σ=0.01..0.20) on 300 test samples
10. Attention rollout: heatmaps of where the model focuses
11. Final summary

## Test set results

| Metric | Value |
|---|---|
| Accuracy | 99.23% |
| Precision | 99.00% |
| Recall | 99.47% |
| F1-Score | 99.24% |
| AUC-ROC | 99.96% |

## Interactive demo

A Streamlit app classifies face photos: upload an image and get a Real/AI-Generated label with its probability. Three models are available (EfficientNet-B0, ViT-Base/16, ResNet-50), with weights loaded from the Hugging Face hub.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To deploy on Streamlit Community Cloud (free), push the repo to GitHub and connect it at streamlit.io.

## Notebook structure

```
real-or-fake-faces-with-vit.ipynb
├── 1. Setup & Installation
├── 2. Dataset Extraction
├── 3. Exploratory Data Analysis (EDA)
├── 4. Dataset Split & Preprocessing
├── 5. ViT Model Initialization
├── 6. Hyperparameter Configuration and Training
├── 7. Model Evaluation
├── 8. Baseline Comparison (ResNet-50, EfficientNet-B0)
├── 9. Robustness Testing + Attention Rollout
└── 10. Final Summary
```

## Tech stack

- Python
- PyTorch + torchvision
- timm (ViT-Base/16, EfficientNet-B0)
- scikit-learn (evaluation metrics)
- pandas, matplotlib, seaborn
- PIL

Runs on Kaggle (dataset path `/kaggle/input/...`, output `/kaggle/working/...`).

## Output files

- `best_vit_model.pth`, `best_resnet50.pth`, `best_efficientnet_b0.pth`
- `evaluation_results.csv`
- `training_curves.png`, `confusion_matrix.png`, `roc_curve.png`
- `baseline_comparison.png`, `robustness_analysis.png`, `attention_maps.png`

## Notes

- Seed `42` for reproducibility
- The notebook runs on Kaggle with a GPU (CUDA)
- Robustness testing uses a 300-image subset of the test set for speed
