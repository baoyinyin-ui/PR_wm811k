# CNN-AUG: Latent-Space Data Augmentation for Wafer Map Defect Classification

This repository provides research code for **class-imbalance-aware wafer map defect classification** using latent-space data augmentation. The implementation includes exploratory data analysis, conventional machine-learning baselines, a convolutional autoencoder (CAE)-based latent-space augmentation pipeline, CNN classification, and evaluation utilities.

The code is released to support reproducibility of the experiments described in the manuscript:

> **Class-Imbalance Aware Wafer Map Defect Classification via Latent-Space Data Augmentation**

---

## Overview

Wafer map defect classification is often affected by severe class imbalance, especially for rare but industrially important defect types. This project explores a latent-space augmentation strategy in which wafer maps are first encoded into a compact representation by a convolutional autoencoder, then perturbed in the learned latent space to generate additional training samples for minority classes.

The repository contains two main notebooks:

| File | Description |
|---|---|
| `predict_base_1.ipynb` | Data exploration, wafer-map preprocessing, handcrafted feature extraction, and traditional machine-learning baselines such as SVM, Logistic Regression, Random Forest, and Voting Classifier. |
| `predict_base_2.ipynb` | CAE-based latent-space augmentation, CNN classifier training, performance evaluation, confusion matrices, ROC/PR curves, occlusion sensitivity analysis, and ablation-related experiments. |

> Note: The uploaded notebook file `predict_base_2(1).ipynb` is recommended to be renamed as `predict_base_2.ipynb` before releasing the repository.

---

## Repository Structure

```text
.
├── README.md
├── predict_base_1.ipynb
├── predict_base_2.ipynb
├── LSWMD.pkl                 # Dataset file; not included by default
├── results/                  # Generated figures, metrics, and CSV outputs
└── requirements.txt          # Optional dependency file
```

---

## Dataset

The notebooks expect the wafer map dataset file:

```text
LSWMD.pkl
```

By default, the notebooks load the dataset from the project root:

```python
df = pd.read_pickle("./LSWMD.pkl")
```

Please place `LSWMD.pkl` in the repository root, or modify the path in the notebooks accordingly.

The code uses the following information from the dataset:

- `waferMap`: wafer map image array
- `failureType`: defect category label
- `waferMapDim`: original wafer map size
- `waferIndex`: removed during preprocessing if present

The experiments focus on the labeled single-defect wafer maps and use eight defect classes:

```text
Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-full
```

---

## Environment

The code was written in Python and uses TensorFlow/Keras, scikit-learn, NumPy, Pandas, SciPy, scikit-image, and Matplotlib.

A typical environment can be created as follows:

```bash
conda create -n cnn_aug python=3.9
conda activate cnn_aug

pip install numpy pandas matplotlib scipy scikit-image scikit-learn tensorflow keras seaborn jupyter
```

If you prefer using `pip` only:

```bash
python -m venv cnn_aug_env
source cnn_aug_env/bin/activate  # Linux/macOS
# cnn_aug_env\Scripts\activate   # Windows

pip install numpy pandas matplotlib scipy scikit-image scikit-learn tensorflow keras seaborn jupyter
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

### 2. Prepare the dataset

Place `LSWMD.pkl` in the repository root:

```text
your-repository-name/
├── LSWMD.pkl
├── predict_base_1.ipynb
└── predict_base_2.ipynb
```

### 3. Launch Jupyter

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

### 4. Run the notebooks

Recommended order:

1. `predict_base_1.ipynb`
   - dataset inspection
   - target distribution visualization
   - wafer-map preprocessing
   - handcrafted feature extraction
   - traditional machine-learning baselines

2. `predict_base_2.ipynb`
   - wafer-map resizing to `26 × 26`
   - one-hot image encoding into `26 × 26 × 3`
   - convolutional autoencoder training
   - latent-space perturbation and sample generation
   - CNN classifier training
   - metric evaluation and visualization

---

## Method Summary

### 1. Wafer Map Preprocessing

The original wafer maps may have different spatial sizes. In the CNN-based pipeline, each wafer map is resized to:

```text
26 × 26
```

Then each wafer map is converted into a three-channel one-hot representation:

```text
26 × 26 × 3
```

### 2. Latent Representation Learning

A convolutional autoencoder is trained to reconstruct wafer maps. The encoder maps each wafer map into a latent representation:

```text
13 × 13 × 64
```

The simplified CAE structure is:

```text
Input wafer map
      ↓
Conv2D
      ↓
MaxPooling
      ↓
Latent representation
      ↓
Conv2DTranspose
      ↓
UpSampling
      ↓
Reconstructed wafer map
```

### 3. Latent-Space Augmentation

After encoding the wafer maps, Gaussian noise is injected into the latent representation:

```python
z_aug = z + N(0, 0.1)
```

The decoder then maps the perturbed latent representations back to wafer-map-like samples. In the notebook, the target number of samples per defect class is set to:

```python
target_count = 10000
```

### 4. CNN Classification

The classifier uses a lightweight CNN architecture:

```text
Input: 26 × 26 × 3
Conv2D(16, 3×3)
Conv2D(64, 3×3)
Conv2D(128, 3×3)
Flatten
Dense(512)
Dense(128)
Dense(8, softmax)
```

The model is trained with:

```text
Optimizer: Adam
Loss: categorical cross-entropy
Epochs: 30
Batch size: 1024
```

---

## Evaluation

The notebooks report the following metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

Additional analysis includes:

- occlusion sensitivity analysis
- comparison between non-augmented and augmented CNN training
- ablation-style CNN variants, such as removing convolutional or dense layers

---

## Reproducibility Notes

Some random seeds are fixed in the notebooks, for example:

```python
random_state = 42
```

and

```python
random_state = 2019
```

However, exact results may still vary due to:

- GPU nondeterminism
- TensorFlow/Keras version differences
- random latent-space perturbation
- dataset split variation
- hardware and CUDA/cuDNN differences

For stricter reproducibility, it is recommended to explicitly set all random seeds for `numpy`, `random`, and `tensorflow`, and to record the exact software and hardware environment.

---

## Generated Outputs

Depending on the executed cells, the notebooks may generate:

```text
A.jpg
B.jpg
CD.jpg
2-A.jpg
2-B.jpg
test_roc_data_model.csv
test_pr_data_model.csv
```

These files are used for visual analysis and plotting ROC/PR curves. It is recommended to save generated files under a dedicated `results/` directory when preparing the public repository.

---


Please update the BibTeX entry after the paper is accepted or formally published.

---

## License

Please add a license file before public release. For academic open-source release, common choices include:

- MIT License
- Apache License 2.0
- BSD 3-Clause License

If the dataset license does not allow redistribution, do not upload `LSWMD.pkl` directly. Instead, provide instructions for users to obtain the dataset from the original source.

---

## Contact

For questions, issues, or reproducibility discussions, please open an issue in this repository or contact the authors.
