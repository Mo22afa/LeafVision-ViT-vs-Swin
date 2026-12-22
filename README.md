# LeafVision — ViT vs Swin Transformer

Plant disease classification using Vision Transformer (ViT) and Swin Transformer, featuring a comparative performance analysis on the PlantVillage dataset using TensorFlow.

## Dataset

- PlantVillage: 20,638 images across 15 classes
- Training: 16,510 images
- Validation: 2,064 images
- Testing: 2,064 images
- Stratified 80/10/10 split

## Model Architectures

### Vision Transformer (ViT)
- Patch and positional embeddings
- Multi-head self-attention
- Six Transformer encoder blocks

### Swin Transformer
- Hierarchical feature extraction
- Window-based and shifted-window attention
- Patch merging
- Four hierarchical stages

## Performance Comparison

| Test metric | ViT | Swin Transformer |
|---|---:|---:|
| Accuracy | 97.58% | **99.27%** |
| Macro Precision | 97.52% | **99.20%** |
| Macro Recall | 97.66% | **98.80%** |
| Macro F1-Score | 97.56% | **98.99%** |
| Misclassified images | 50 | **15** |

Both models were evaluated on the same held-out test split. Results are taken from the notebook's recorded outputs.

## Visual Results

### Dataset Exploration

![PlantVillage sample images](LeafVision-figures/assets/dataset_samples.png)

![Class distribution](LeafVision-figures/assets/class_distribution.png)

### Training and Validation

#### Vision Transformer (ViT)

![ViT training curves](LeafVision-figures/assets/vit_training.png)

#### Swin Transformer

![Swin training curves](LeafVision-figures/assets/swin_training.png)

### Confusion Matrices

| ViT | Swin Transformer |
|---|---|
| ![ViT confusion matrix](LeafVision-figures/assets/vit_confusion_matrix.png) | ![Swin confusion matrix](LeafVision-figures/assets/swin_confusion_matrix.png) |

### Correct Predictions

#### ViT

![ViT correct predictions](LeafVision-figures/assets/vit_correct.png)

#### Swin Transformer

![Swin correct predictions](LeafVision-figures/assets/swin_correct.png)

### Misclassification Analysis

#### ViT

![ViT misclassified images](LeafVision-figures/assets/vit_errors.png)

#### Swin Transformer

![Swin misclassified images](LeafVision-figures/assets/swin_errors.png)

## Notebook

[View the complete experiment notebook](project%20TIV%20and%20Swin.ipynb)

## Project Features

- Exploratory data analysis
- Stratified data splitting
- Image preprocessing and augmentation
- Custom Transformer architectures
- Training and validation curves
- Confusion matrices
- Prediction visualization and misclassification analysis

## Technologies

Python, TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn and Kaggle.

## Limitations

- Different training schedules limit strictly controlled architectural comparisons.
- Cross-split duplicate images and real-world field generalization have not been independently verified.

## Conclusion

Swin Transformer achieved higher scores across all reported test metrics, improving accuracy by 1.69 percentage points and reducing misclassifications by 70% in this experiment.

## Author

Mostafa Abdalwhab
