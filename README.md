![LeafVision compares global ViT attention and a shifted Swin window. Test accuracy was 97.58% for ViT and 99.27% for Swin.](LeafVision-figures/assets/leafvision.png)

<p align="center">
  <a href="LeafVision_ViT_vs_Swin.ipynb"><strong>Open the comparison notebook</strong></a>
  &nbsp; · &nbsp;
  <a href="https://www.kaggle.com/datasets/emmarex/plantdisease">PlantVillage dataset</a>
  &nbsp; · &nbsp;
  <a href="#reproduce-the-experiment">Run on Kaggle</a>
  &nbsp; · &nbsp;
  <a href="#visual-results">Visual results</a>
</p>

# LeafVision · ViT vs. Swin Transformer

Two vision transformers trained from scratch classify bell pepper, potato and tomato leaves across 15 PlantVillage categories. Both models saw the same 2,064 test images.

**Swin made 35 fewer mistakes, a 70% reduction.** ViT reached 97.58% accuracy with roughly a quarter of the parameters. That makes ViT the smaller model and Swin the more accurate one in this experiment.

## Test results

| Model | Correct | Errors | Accuracy | Macro precision | Macro recall | Macro F1 |
|:---|---:|---:|---:|---:|---:|---:|
| ViT | 2,014 | 50 | 97.58% | 97.52% | 97.66% | 97.56% |
| **Swin** | **2,049** | **15** | **99.27%** | **99.20%** | **98.80%** | **98.99%** |

Macro scores give each class equal weight. For example, the 15 healthy potato leaves count as much as the 321 tomato yellow leaf curl virus images when computing macro recall.

### Which classes account for the difference?

![Errors across the 15 test classes. Swin made seven fewer errors each on tomato early blight, target spot and bacterial spot.](LeafVision-figures/assets/test_errors_by_class.png)

- **Tomato early blight, target spot and bacterial spot** each contributed seven fewer errors. Together, those three classes accounted for 21 of the 35 net additional correct predictions.
- **Healthy potato and bell pepper bacterial spot** each had one error with Swin and none with ViT. One missed healthy potato leaf lowered recall for that class to 93.33%.
- **Potato late blight** had three errors with each model. Equal counts alone cannot tell us whether the two models missed the same images.

## Model design

ViT lets each patch attend to every other patch from the first block. Swin starts with smaller patches, shifts the boundaries of local windows and merges neighboring features across stages. The opening diagram shows the same 14 × 14 grid size in ViT and in stage 3 of Swin. The dashed lines mark the original window boundaries.

| Architecture | Vision Transformer | Swin Transformer |
|:---|:---|:---|
| Input | 224 × 224 RGB | 224 × 224 RGB |
| Initial patch | 16 × 16 pixels | 4 × 4 pixels |
| Initial token grid | 14 × 14 | 56 × 56 |
| Position information | Learned positional embeddings | Learned relative position bias |
| Attention | Global, 4 heads | 7 × 7 windows, 3 / 6 / 12 / 24 heads |
| Depth | 6 encoder blocks | 4 stages, 2 blocks each |
| Trainable parameters | 1,315,343 | 5,132,841 |

## Training and validation

The models shared a training pipeline, a 50-epoch budget and the same callback settings. Each run selected the checkpoint with the lowest validation loss. ViT stopped after 44 epochs and Swin completed 50.

| Model | Selected epoch | Validation loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|:---|---:|---:|---:|---:|---:|---:|
| ViT | 34 | 0.0560 | 98.59% | 98.90% | 98.73% | 98.81% |
| Swin | 48 | 0.0383 | 99.13% | 98.77% | 99.10% | 98.93% |

![ViT training and validation curves, with epoch 34 selected](LeafVision-figures/assets/vit_training.png)

![Swin training and validation curves, with epoch 48 selected](LeafVision-figures/assets/swin_training.png)

## Visual results

The figures below come from the saved notebook outputs. Select a matrix to inspect the counts at full size.

| ViT confusion matrix | Swin confusion matrix |
|:---:|:---:|
| [![ViT confusion matrix](LeafVision-figures/assets/vit_confusion_matrix.png)](LeafVision-figures/assets/vit_confusion_matrix.png) | [![Swin confusion matrix](LeafVision-figures/assets/swin_confusion_matrix.png)](LeafVision-figures/assets/swin_confusion_matrix.png) |

<details>
<summary><strong>Dataset samples and class distribution</strong></summary>

![One PlantVillage image per class](LeafVision-figures/assets/dataset_samples.png)

![PlantVillage class distribution](LeafVision-figures/assets/class_distribution.png)

</details>

<details>
<summary><strong>Correct predictions · one example per class for each model</strong></summary>

### Vision Transformer

![ViT correct predictions](LeafVision-figures/assets/vit_correct.png)

### Swin Transformer

![Swin correct predictions](LeafVision-figures/assets/swin_correct.png)

</details>

<details>
<summary><strong>Incorrect predictions · nine sampled ViT errors and all 15 Swin errors</strong></summary>

### Vision Transformer

![Nine sampled ViT errors](LeafVision-figures/assets/vit_errors.png)

### Swin Transformer

![All 15 Swin errors](LeafVision-figures/assets/swin_errors.png)

</details>

## Reproduce the experiment

1. [Download the comparison notebook](https://raw.githubusercontent.com/Mo22afa/LeafVision-ViT-vs-Swin/main/LeafVision_ViT_vs_Swin.ipynb) and import it into Kaggle. Enable a GPU.
2. Attach [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease). In Cell 3, point `data_dir` to the folder containing the 15 class directories.
3. Run the notebook in order. Training saves `vit.weights.h5` and `swin.weights.h5` in the working directory. Cells 40–41 compare the current runs without another prediction pass.

| Setting | Shared configuration |
|:---|:---|
| Dataset | 20,638 images, stratified 80/10/10 split, seed 42 |
| Training / validation / test | 16,510 / 2,064 / 2,064 images |
| Preprocessing | RGB, resize to 224 × 224, divide by 255 |
| Training augmentation | Horizontal and vertical flips, rotation up to 18°, zoom up to 10% |
| Optimizer | AdamW, initial learning rate 0.0003, weight decay 0.0001, global clip norm 1.0 |
| Loss and batch size | Sparse categorical cross-entropy, 32 images per batch |
| Callbacks | Save the lowest validation loss, halve the rate after 3 stalled epochs, stop after 10 |

**Environment** · Python, TensorFlow 2.21.0, Keras, NumPy, pandas, scikit-learn, Pillow, Matplotlib and Seaborn.

The comparison notebook links to the [original figures](LeafVision-figures/assets) to keep its preview small. The [original Kaggle export](project%20TIV%20and%20Swin.ipynb) embeds the full image outputs. The repository does not include trained weights.

## Interpretation and limitations

Swin led all four test metrics on this split, with 3.90 times as many trainable parameters. The models also differ in patch size, depth and training duration, so the experiment cannot isolate the effect of shifted windows. Cross-split duplicates and performance on independently collected field photos remain unverified.

**Author** · Mostafa Abdalwhab
