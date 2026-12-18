# 🛰️ Terrascan

**Satellite terrain classification with a custom PyTorch CNN.**

Terrascan classifies satellite images into four terrain / weather categories: **cloudy**, **desert**, **green area**, and **water**. It reaches **96.8% accuracy** on a held-out test set.

## Results

| Split      | Images | Accuracy |
|------------|-------:|---------:|
| Train      | 3,941  | ~98% (final epoch) |
| Validation | 845    | up to 99.3% |
| **Test**   | 845    | **96.80%** |

Per-class performance on the test set:

| Class      | Precision | Recall | F1-score |
|------------|:---------:|:------:|:--------:|
| cloudy     | 0.91 | 0.98 | 0.95 |
| desert     | 0.97 | 0.98 | 0.98 |
| green_area | 1.00 | 0.92 | 0.96 |
| water      | 1.00 | 0.99 | 0.99 |

The weakest spot is *green_area* recall (some images get predicted as another class, mostly cloudy), which the confusion matrix in the notebook shows in detail.

## Dataset

[Satellite Image Classification](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification) by Mahmoud Reda on Kaggle (5,631 images, 4 classes). The notebook downloads it automatically with `opendatasets` into `satellite-image-classification/`. It is not stored in this repo.

The data is split **70 / 15 / 15** (train / validation / test) with a fixed seed (`42`) for reproducibility.

## Model

`AdvancedSatelliteCNN`: four convolutional blocks followed by a small classifier head.

```
Input (3 x 224 x 224)
 ├─ Conv(3→32)    + BatchNorm + ReLU + MaxPool
 ├─ Conv(32→64)   + BatchNorm + ReLU + MaxPool
 ├─ Conv(64→128)  + BatchNorm + ReLU + MaxPool
 ├─ Conv(128→256) + BatchNorm + ReLU + MaxPool
 ├─ Flatten → Linear(50176→256) + BatchNorm + ReLU + Dropout(0.4)
 └─ Linear(256→4)
```

**Training setup**

| Setting       | Value |
|---------------|-------|
| Optimizer     | Adam, lr = 1e-4 |
| Loss          | Cross-entropy |
| Epochs        | 15 |
| Batch size    | 32 |
| Input size    | 224 × 224, ImageNet mean/std normalisation |
| Augmentation  | Random horizontal and vertical flips (training only) |

## Project structure

```
terrascan/
├── model.ipynb                    # Data loading, training, evaluation, inference
├── requirements.txt
├── Test image/                    # Sample images for trying the classifier
├── satellite-image-classification/  # Dataset (auto-downloaded, git-ignored)
├── README.md
├── LICENSE
└── .gitignore
```

## Getting started

### 1. Clone and create an environment

```bash
git clone https://github.com/<your-username>/terrascan.git
cd terrascan

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

For GPU training, install the CUDA build of PyTorch first by following the selector at [pytorch.org](https://pytorch.org/get-started/locally/). Then:

```bash
pip install -r requirements.txt
```

The code falls back to CPU automatically if no GPU is found (training will be much slower).

### 3. Set up Kaggle access

`opendatasets` asks for your Kaggle username and API key the first time it runs. Create a key at <https://www.kaggle.com/settings> → **API** → **Create New Token**. Never commit `kaggle.json`; it is already in `.gitignore`.

### 4. Run the notebook

```bash
jupyter lab
```

Open `model.ipynb` and run all cells. It will download the data, train the model, print test metrics, and plot the confusion matrix.

## Classifying your own image

At the bottom of the notebook, point `image_path` at any image:

```python
image_path = r"Test image/your_image.jpg"
```

Running that cell shows the image along with the predicted class and confidence score.

## Possible improvements

- Fine-tune a pretrained backbone (e.g. ResNet-18 / EfficientNet) and compare it with this from-scratch CNN
- Add a learning-rate scheduler and early stopping (validation loss is a bit noisy between epochs)
- Save the best checkpoint by validation accuracy
- Add stronger augmentation (colour jitter, random crops, rotations)
- Wrap inference in a small Gradio / Streamlit demo

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- Dataset: [mahmoudreda55 on Kaggle](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)
- Built with [PyTorch](https://pytorch.org/)
