# Part 2: Computer Vision Problem Formulation and CNN Prototype
## Problem Statement
You are given an image-based dataset. Your task is to formulate a computer vision problem and build a basic CNN-based prototype to solve it.

The focus of this part is to understand how CNNs use convolution, pooling, activation functions, and dense layers to learn visual patterns from image
## Dataset
Use the relevant Part 2 dataset from the shared folder:

https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

## Project Overview

This project builds a **Convolutional Neural Network (CNN)** that automatically classifies images of flat manufactured component surfaces into one of four defect categories. It simulates a real-world **automated surface quality inspection system** as used on industrial production lines.

Looking at the dataset images, each image shows a **gray flat panel with a rounded-rectangle shape** representing the top surface of a manufactured component as captured by an overhead inspection camera. The four classes correspond to the most common surface defect types in industrial QA:

| Class | Description | Visual Signature |
|---|---|---|
| `normal` | Clean surface - no defect | Flat gray, near-grayscale, uniform texture |
| `scratch` | Fine linear surface marks | Thin colored diagonal lines across the surface |
| `dent` | Circular surface depression | Dark outer ring + bright specular highlight at center |
| `stain` | Discoloured surface contamination | Brown/reddish irregular blobs on the gray surface |

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up the dataset
Extract the zip file so the `images/` folder sits next to `notebook.ipynb`:
```
notebook.ipynb
images/
    normal/
    scratch/
    dent/
    stain/
```

### 3. Run the notebook
Open `notebook.ipynb` in Jupyter and run cells **top to bottom**.
> Do NOT skip any cell — each depends on variables defined in the cells before it.

## Project Structure

```
part-2-cnn-computer-vision/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
├── sample_predictions/
│   └── prediction_outputs.png
└── results/
    ├── accuracy_loss_curves.png    ← Training history chart
    └── confusion_matrix.png        ← Confusion matrix (raw + normalised)
    ├── augmentation_examples.png    ← Before/after augmentation
    ├── feature_maps.png             ← Conv layer activation visualisation
    ├── class_distribution.png       ← Bar + pie chart of dataset balance
    ├── sample_images.png            ← Grid of sample images per class

```
---
##  Approach & Methodology

### Task 1 — Problem Type: Image Classification

This is a **multi-class image classification** problem (4 classes).

Each image is an overhead photo of a single flat component surface. The **entire image** represents the product .We need to say what type of defect (if any) is present on that surface. We do not need to locate where on the surface the defect sits. This rules out object detection and segmentation. This is an image classification problem as each surface image = one defect label.

Evidence: `labels.csv` assigns exactly one label per image filename, confirming this is a classification task.

### Task 2 — Dataset Exploration

| Property | Value |
|---|---|
| Total images | 480 |
| Images per class | 120 (perfectly balanced) |
| Native image sizes | Mostly 64×64 px; some 96×96 px |
| Color mode | RGB (3 channels) |
| Class imbalance | None - 25% per class ✅ |

**Pixel-level analysis of the real dataset:**

| Class | Mean Brightness | Dark pixels % | Color variance | R–B channel diff |
|---|---|---|---|---|
| normal | 193.8 | 0.99% | 0.24 | 0.02 |
| scratch | 145.0 | 10.11% | 8.42 | 14.75 |
| dent | 164.6 | 13.35% | 5.45 | 3.03 |
| stain | 156.4 | 11.10% | 20.86 | 9.16 |

**Key insight:** The classes have very distinct statistical fingerprints that a CNN can reliably learn:
- `normal` is near-perfect grayscale (color variance ≈ 0.24, R ≈ G ≈ B ≈ 193) - the flattest surface
- `stain` is the most colorful (color variance = 20.86) - brownish blobs break the gray uniformity
- `scratch` and `dent` introduce dark marks (10–13% dark pixels) plus `scratch` has a strong R-B imbalance (14.75) from the tinted lines
- These differences give the CNN clear, learnable visual signals per class

---

### Task 3 — Preprocessing Pipeline

```
Raw images (mixed 64×64 / 96×96, uint8, 0–255)
         ↓
1. convert('RGB')  → Ensure exactly 3 channels (handles edge cases)
2. resize(64, 64)  → Standardise all images to 64×64
3. / 255.0         → Normalise pixel values to [0.0, 1.0]
4. to_categorical  → One-hot encode: 'dent' → [0, 0, 1, 0]
5. train_test_split → 70% train / 15% val / 15% test (stratified)
6. ImageDataGenerator → Augment training images on-the-fly
```

**Augmentation settings (training images only):**
```python
horizontal_flip=True       # A defect surface remains valid when mirrored
rotation_range=10          # ±10° — realistic camera alignment variation
zoom_range=0.08            # ±8% — minor distance variation
width_shift_range=0.05     # ±5% shift
height_shift_range=0.05
```
Augmentation was kept conservative as aggressive transforms could destroy the orientation cues in scratch lines and dent circles.

---

### Task 4 — CNN Architecture

```
Input: (64, 64, 3)
│
├─ Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(20%)
│  Output: (32, 32, 32)  ← detects low-level edges and color gradients
│
├─ Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(20%)
│  Output: (16, 16, 64)  ← combines into textures, circular shapes, lines
│
├─ Conv2D(128, 3×3) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(20%)
│  Output: (8, 8, 128)   ← recognises full defect patterns
│
├─ Flatten()  →  8,192 values
├─ Dense(256, relu) → Dropout(40%)
└─ Dense(4, softmax)  →  [p_normal, p_scratch, p_dent, p_stain]
```

**Model size:** ~2.19 million parameters  
**Optimizer:** Adam | **Loss:** Categorical Crossentropy  
**Callbacks:** EarlyStopping (patience=12) + ReduceLROnPlateau (factor=0.5, patience=5)

---

### Task 5 — Training & Results

**Training run:**
- Max epochs: 60 | **Actual epochs run: 49** (EarlyStopping triggered)
- Batch size: 32 | Hardware: CPU

**Final performance:**

| Split | Accuracy |
|---|---|
| Training | 98.2% |
| Validation | 90.3% |
| **Test (unseen data)** | **93.1%** |

**Per-class results on test set (72 images total, 18 per class):**

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| normal | 1.00 | 0.89 | 0.94 |
| scratch | 1.00 | 0.83 | 0.91 |
| dent | 0.78 | 1.00 | 0.88 |
| stain | 1.00 | 1.00 | 1.00 |
| **Macro avg** | **0.95** | **0.93** | **0.93** |

---

##  Observations & Analysis

### What worked well
- **Stain: 100% precision and recall** - the brownish colored blobs are the most visually distinct class. The CNN learnt to separate them easily from the near-grayscale background.
- **Normal and scratch: 100% precision** - when the model predicts these classes, it is always correct. For a QA system, this matters critically: no scratched components are mistakenly approved.
- **Dent: 100% recall** - every actual dent in the test set was detected. No dent was missed.

### Where the model hesitates
- **Dent precision = 0.78** - some non-dent images were incorrectly labelled as dent. The subtle circular shadow pattern can resemble certain normal surface grain variations at 64×64 resolution.
- **Scratch recall = 0.83** - 3 scratch images went undetected. Fine scratch lines are sometimes very faint and can blend with surface texture at low resolution. A higher input resolution or a lower decision threshold for this class would help.

### Training behaviour
- The train-val accuracy gap (~8%) indicates mild overfitting expected with only 336 training images.
- EarlyStopping correctly halted at epoch 49 and restored the best weights.
- ReduceLROnPlateau fired during training to fine-tune past plateaus.

---

## 🧠 CNN Concepts (Task 6)

### What is Convolution?
A small filter (e.g. 3×3 matrix) slides across the image. At each position it multiplies its values with the pixels underneath and sums the result producing one number per position (a **feature map**). Different filters learn different things: one fires on the diagonal line of a scratch; another on the dark boundary of a dent; another on the brown color of a stain. The CNN learns its own optimal filters during training we do not hand-design them.

### Why is Pooling used?
MaxPooling keeps only the maximum value in each 2×2 block, halving the spatial resolution. This reduces computation, introduces **translation invariance** (a dent slightly off-centre still looks the same after pooling), and prevents overfitting by compressing the feature maps.

### Why ReLU?
`f(x) = max(0, x)` zeroes out negative activations. Compared to sigmoid/tanh: no vanishing gradient for large inputs, fast to compute, and produces **sparse activations**- only neurons relevant to the current image fire. This allows deeper networks to train efficiently without gradients collapsing to near-zero.

### Why CNNs beat Dense Networks for images?
A Dense network on a 64×64 image flattens it to 12,288 inputs. Each pixel treated independently with no spatial awareness. A CNN's 3×3 filter has just 9 **shared** parameters scanned across the whole image. The same scratch pattern is recognised wherever it appears on the surface.Dense networks cannot do this without seeing every position in every training image.

| | Dense Network | CNN |
|---|---|---|
| Layer-1 parameters | 12,288 × 256 = 3.1 M | 32 filters × 9 = 288 |
| Understands spatial structure | ❌ | ✅ |
| Finds defect wherever it appears | ❌ | ✅ |
| Suited for images | ❌ | ✅ |

---

## 🏭Task 7 — Business Use Case: Industrial Surface Quality Inspection

### What the images represent
Looking at the dataset directly: each image is an overhead photo of a **flat gray component panel with a rounded-rectangle shape** the kind of surface you see on stamped metal panels, injection-moulded casings, painted parts, or coated tiles. The three defect types - scratch, dent, and stain are the **most common surface failure modes** in precision component manufacturing.

### The real-world problem
On a production line making flat panel components, every unit must be visually inspected before shipping or assembly. Current challenges:
- Human inspectors check ~60 parts/min - a bottleneck on high-volume lines
- Fatigue degrades inspection quality over long shifts
- Fine scratches are easily missed by the naked eye
- No automatic digital record of rejection patterns or defect rates

### The CNN solution

```
Component exits production line
         ↓
Overhead camera captures surface image  (~5 ms)
         ↓
CNN model classifies the surface        (~2 ms on GPU)
         ↓
  normal  → component passes ✅
  scratch / dent / stain → rejected by air-jet or robotic arm ❌
         ↓
Result auto-logged: timestamp, image, class, confidence score
```

### Business impact

| Metric | Manual Inspection | CNN System |
|---|---|---|
| Throughput | ~60 units/min | 1,000+ units/min |
| Consistency | Degrades with fatigue | 100% consistent, every unit |
| Defect catch rate | ~85% | 93%+ (this model, 480 training images) |
| False approvals (defect passed as normal) | Variable | 0% for scratch/stain in test set |
| Logging | Paper records | Automatic digital trail per unit |
| Cost | Labour every shift | One-time training + camera hardware |

### Applicable industries
The flat panel surface + scratch / dent / stain defect types in this dataset map directly to real production lines across several industries:

| Industry | Specific Application |
|---|---|
| **Sheet metal fabrication** | Inspect stamped metal panels for scratches and dents before pressing or coating |
| **Automotive body manufacturing** | Paint surface QC on car body panels - detecting dents and stain contamination before final assembly |
| **Consumer electronics** | Casing and back-panel inspection for laptops, phones, and tablets leaving the production line |
| **Appliance manufacturing** | Painted steel panel inspection for fridges, washing machines, and ovens before packaging |
| **Ceramic / tile production** | Surface scratch and stain detection on floor and wall tiles before dispatch |
| **Aerospace composites** | Flat panel surface inspection for scratches that compromise protective coating integrity |

### Why this matters beyond inspection speed
Every rejection event is logged with the image, class, and confidence score. Over time, this creates a **defect trend database** .For example, if dents cluster at a certain time of day or after a specific machine step, the system reveals where on the production line the defect originates. This enables **root cause analysis and preventive maintenance**, not just reactive rejection.

---

## 🔄 Potential Improvements

| Improvement | Expected Benefit |
|---|---|
| More training data (500+ per class) | Reduce train-val accuracy gap |
| Higher input resolution (128×128) | Better detection of fine scratches |
| Transfer learning (MobileNetV2, EfficientNet) | Higher accuracy with same data volume |
| Focal loss for scratch class | Address the 17% missed-scratch rate |
| Test-time augmentation (TTA) | Boost robustness by averaging multiple predictions |
| Lower decision threshold for scratch | Trade some precision for higher recall on the hardest class |

---

## 📦 Dependencies

```
tensorflow>=2.21.0
numpy>=2.4.2
matplotlib>=3.10.8
scikit-learn>=1.8.0
Pillow>=12.1.1
pandas>=3.0.1
seaborn>=0.13.2
```

Install all: `pip install -r requirements.txt`

---
