# Image Analysis: K‑Means vs Autoencoder

This repository implements two techniques for image analysis—**K‑Means clustering** and an **autoencoder neural network**—and compares their performance on the CIFAR‑10 dataset.  The project re‑creates key components of an academic study that compared unsupervised clustering with representation learning for segmenting and extracting features from images.

## Overview

1. **K‑Means Clustering** – Uses the scikit‑learn implementation of K‑Means to partition image pixels into a set number of clusters.  After flattening the images, the algorithm groups pixels of similar color or texture into clusters.  The results illustrate how unsupervised clustering can be used for image segmentation or color quantization.
2. **Autoencoder** – Defines a simple convolutional autoencoder using TensorFlow/Keras.  The autoencoder learns a compressed representation of images (the “latent space”) and reconstructs them.  The latent features can be used for downstream tasks such as clustering or classification.

The code loads the CIFAR‑10 dataset, preprocesses it, trains both models and visualizes sample outputs.  You can extend the notebooks to experiment with different numbers of clusters, deeper autoencoder architectures or other evaluation metrics.

## Running the Scripts

### Prerequisites

- Python 3.8+
- See `requirements.txt` for required packages (TensorFlow, scikit‑learn, matplotlib).

```bash
pip install -r requirements.txt
```

### Training and Evaluation

Run the script to train both models and view results:

```bash
python kmeans_autoencoder.py
```

The script prints training progress and displays reconstructed images and cluster assignments.

## License

This repository is provided under the MIT License for educational and research purposes.