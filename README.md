# Natural Scene Image Classification — CNNs vs. Transfer Learning

A comparison of three deep-learning approaches to classifying natural-scene images into six categories, using the [Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). The project benchmarks a from-scratch baseline CNN, a purposefully tuned "improved" CNN, and a DenseNet121 transfer-learning model — and surfaces a result that's easy to miss: **the custom CNN outperformed the ImageNet-pretrained network.**

> Originally produced as a group assignment for the Deep Learning course at Tilburg University. See [Contributors](#contributors) for individual roles.

---

## The task

Six classes — `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street` — with a deliberately hard twist: images are downsampled to **42×42 px** and Gaussian noise is injected during loading (this preprocessing was fixed by the assignment and not modified). The central difficulty is that several classes share textures and colour palettes (glacier vs. mountain, glacier vs. sea), so the models must separate visually similar scenes from low-resolution, noisy inputs.

## Results

| Model | Test accuracy | Macro F1 | Notes |
|---|---|---|---|
| Baseline CNN | ~78.6% | ~0.72 | 3 conv blocks, flatten + dense |
| **Improved CNN** | **~81.2%** | **~0.83** | BatchNorm, extra conv layer, global pooling, dropout, Nadam + LR scheduling |
| DenseNet121 (transfer learning) | ~76% | ~0.77 | ImageNet weights frozen, custom classifier head |

*Per-class AUC for the improved model ranged ~0.93–0.99. Lowest recall was on `glacier` and `mountain`, as expected given their visual overlap.*

## Key finding: when transfer learning *doesn't* win

DenseNet121 carries ImageNet weights learned on 224×224 photographs. At a 42×42 input, most of that pretrained spatial detail can't be used — the feature hierarchy is built for resolutions this task never provides. As a result, a compact CNN trained directly on the target distribution **beat the much larger pretrained model**. It's a useful reminder that transfer learning is a tool with preconditions, not a default that always helps.

## What made the improved CNN better

The gains over the baseline came from deliberate, one-at-a-time changes rather than random search:

- **Batch normalization** after each conv layer — faster, more stable convergence.
- **An extra convolutional layer** in the third block — more capacity for fine-grained features.
- **Global max pooling** instead of `Flatten` — far fewer parameters, less overfitting.
- **Dropout (0.3)** — regularization tuned down from 0.5 to preserve useful capacity.
- **Nadam optimizer + `ReduceLROnPlateau`** — better late-stage optimization once validation loss plateaued.
- **Early stopping** with best-weight restoration.

Each change was validated against the previous configuration before being kept.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── intel_image_classification.ipynb   # full pipeline: load → visualise → train → evaluate
└── report/                            # written report (optional)
```

The dataset itself is **not** included (it's large and publicly hosted). Download it from Kaggle and point `dataset_dir` in the notebook at the `seg_train` folder.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook intel_image_classification.ipynb
```

The notebook was developed in Google Colab; the first cells handle Google Drive mounting and can be skipped or adapted if you run locally. Training the three models takes roughly 30–60 minutes on a GPU.

## Tech stack

Python · TensorFlow / Keras · scikit-learn · NumPy / pandas · Matplotlib / seaborn

## Contributors

This was a five-person group project. Individual contributions:

- **Maximos Christodoulou** — baseline modeling, results plotting
- **Descha Daemgen** — further-improvements discussion, literature review
- **Daria Dingová** — transfer learning (DenseNet121)
- **Linde Huijben** — baseline modeling, visualizations, baseline improvement
- **Olena Pazyuk** — improved CNN modeling and experiments

## Data & attribution

Uses the Intel Image Classification dataset, publicly available on [Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). Data files © their original authors; used here strictly for educational, non-commercial purposes. All figures and analysis code in this repository were produced by the project authors.
