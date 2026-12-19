# 🛰️ Terrascan

**Satellite terrain classification with PyTorch: a custom CNN trained from scratch vs. a fine-tuned ResNet-18.**

Terrascan classifies satellite images into four terrain / weather categories: **cloudy**, **desert**, **green area**, and **water**. The notebook trains two models on the same data, compares them, and uses Grad-CAM to show what the custom CNN is looking at.

## Results

Both models were evaluated on the same held-out test set (845 images, never used for training or early stopping).

| Model | Parameters | Epochs run | Best val accuracy | **Test accuracy** |
| ----- | ---------- | ---------- | ----------------- | ----------------- |
| Custom CNN (`AdvancedSatelliteCNN`) | 13.2 M | 15 / 15 | 98.34% | **96.09%** |
| ResNet-18 (pretrained, fine-tuned) | 11.2 M | 7 / 15 (early stopped) | 99.88% | **100.00%** |

A few things worth knowing:

- **ResNet-18** converged almost immediately (over 99.8% validation accuracy after the first epoch). Early stopping fired at epoch 7 and restored the best weights.
- **Custom CNN** improves steadily but its validation loss is noisy (for example it dips to 81% accuracy at epoch 2 and 84% at epoch 10 before recovering), which is typical for a from-scratch network trained with a small learning rate and no scheduler.
- A 100% test score on 845 images is very strong. It is probably a sign that this dataset is fairly easy, so treat it as "ResNet-18 solves this benchmark" rather than as a guarantee on real-world imagery.

## What's in the notebook

1. **Data loading**: downloads the Kaggle dataset with `opendatasets`
2. **Preprocessing**: resize to 224×224, ImageNet normalisation, flip augmentation on training data only
3. **Two models**: a custom 4-block CNN and an ImageNet-pretrained ResNet-18 with a new 4-class head
4. **Reusable training loop** with validation each epoch and **early stopping** (patience 5, best weights restored)
5. **Test-set evaluation** for both models
6. **Grad-CAM** heatmaps for the custom CNN
7. **Single-image prediction** with class label and confidence
8. **Confusion matrix, classification report, and loss curves**

## Dataset

[Satellite Image Classification](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification) by Mahmoud Reda on Kaggle: 5,631 images across 4 classes. The notebook downloads it automatically into `satellite-image-classification/`. It is not stored in this repo.

| Split | Share | Images |
| ----- | ----- | ------ |
| Train | 70% | 3,941 |
| Validation | 15% | 845 |
| Test | 15% | 845 |

The split is a random permutation with a fixed seed (`42`), so it is reproducible. Training images get random horizontal and vertical flips; validation and test images only get resize + normalisation. (The two sets are built from two separate `ImageFolder` objects, so augmentation never leaks into evaluation.)

## Models

### Custom CNN: `AdvancedSatelliteCNN`

Four convolutional blocks followed by a small classifier head.

```
Input (3 x 224 x 224)
 ├─ Conv(3→32)    + BatchNorm + ReLU + MaxPool
 ├─ Conv(32→64)   + BatchNorm + ReLU + MaxPool
 ├─ Conv(64→128)  + BatchNorm + ReLU + MaxPool
 ├─ Conv(128→256) + BatchNorm + ReLU + MaxPool
 ├─ Flatten → Linear(50176→256) + BatchNorm + ReLU + Dropout(0.4)
 └─ Linear(256→4)
```

### Transfer learning: ResNet-18

`torchvision`'s ResNet-18 with default ImageNet weights, with the final layer replaced by `Linear(512 → 4)`. All layers are fine-tuned.

### Training setup

| Setting | Value |
| ------- | ----- |
| Optimizer | Adam, lr = 1e-4 |
| Loss | Cross-entropy |
| Max epochs | 15 |
| Early stopping | Validation loss, patience 5, best weights restored |
| Batch size | 32 |
| Input size | 224 × 224, ImageNet mean/std normalisation |
| Augmentation | Random horizontal and vertical flips (training only) |

## Grad-CAM

The notebook includes a from-scratch Grad-CAM implementation (forward/backward hooks on the last convolutional block of the custom CNN). It overlays a heatmap on a test image so you can see which regions drove the prediction, which is a useful sanity check that the model is reacting to terrain features rather than image artefacts.

## Project structure

```
terrascan/
├── models.ipynb                     # Data, both models, training, evaluation, Grad-CAM, inference
├── requirements.txt
├── Test image/                      # Sample images for trying the classifier
├── satellite-image-classification/  # Dataset (auto-downloaded, git-ignored)
├── README.md
├── LICENSE
└── .gitignore
```

## Getting started

### 1. Clone and create an environment

```bash
git clone https://github.com/MIKE-Shaurya/terrascan.git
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

Make sure `requirements.txt` includes: `torch`, `torchvision`, `torchsummary`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `pillow`, `opencv-python`, `opendatasets`, `legacy-cgi`.

The code falls back to CPU automatically if no GPU is found (training will be much slower; ResNet-18 is the faster one to fine-tune).

### 3. Set up Kaggle access

`opendatasets` asks for your Kaggle username and API key the first time it runs. Create a key at [kaggle.com/settings](https://www.kaggle.com/settings) → **API** → **Create New Token**. Never commit `kaggle.json`; it is already in `.gitignore`.

### 4. Run the notebook

```bash
jupyter lab
```

Open `models.ipynb` and run all cells. It will download the data, train both models, print test accuracy for each, and plot the Grad-CAM, confusion matrix, and loss curves.

## Classifying your own image

The notebook's prediction cell uses Google Colab's file-upload widget. Outside Colab, use this snippet after training (it reuses `eval_tf`, `model`, `class_names`, and `device` from the notebook):

```python
import torch
from PIL import Image

img = Image.open("Test image/your_image.jpg").convert("RGB")
x = eval_tf(img).unsqueeze(0).to(device)

model.eval()
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(dim=0)

print(f"Prediction: {class_names[idx.item()].upper()} ({conf.item() * 100:.2f}% confidence)")
```

Swap `model` for `ResNet18_model` to use the fine-tuned ResNet-18 instead.

## Possible improvements

- Add a learning-rate scheduler to smooth out the custom CNN's noisy validation loss
- Save model checkpoints to disk (`torch.save`) so inference doesn't require retraining
- Try stronger augmentation (colour jitter, random crops, rotations)
- Evaluate on a harder, out-of-distribution satellite set to test how well the 100% result generalises
- Wrap inference in a small Gradio / Streamlit demo

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- Dataset: [mahmoudreda55 on Kaggle](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)
- Built with [PyTorch](https://pytorch.org/) and [torchvision](https://pytorch.org/vision/)
