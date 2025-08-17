"""
Image Analysis: K‑Means vs Autoencoder
--------------------------------------

This script loads the CIFAR‑10 dataset, preprocesses the images and trains two
different models:

1. A K‑Means clustering model to segment flattened images into ``n_clusters`` clusters.
2. A simple convolutional autoencoder trained to reconstruct images and
   compress them into a latent space.

After training, the script displays sample reconstructions and prints the
inertia (sum of squared distances) from the K‑Means model.  The autoencoder
demonstrates how unsupervised representation learning can capture high‑level
features of images.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.optimizers import Adam


def load_data(num_samples: int = 5000):
    """Load a subset of the CIFAR‑10 dataset and normalize pixel values."""
    (x_train, _), _ = cifar10.load_data()
    # Normalize to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    return x_train[:num_samples]


def train_kmeans(images: np.ndarray, n_clusters: int = 10) -> KMeans:
    """Flatten images and train a K‑Means clustering model."""
    n_samples, height, width, channels = images.shape
    flattened = images.reshape(n_samples, height * width * channels)
    print(f"Training K‑Means on {n_samples} samples...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(flattened)
    print(f"K‑Means inertia (sum of squared distances): {kmeans.inertia_:.2f}")
    return kmeans


def build_autoencoder(input_shape=(32, 32, 3)) -> Model:
    """Build a simple convolutional autoencoder using Keras."""
    input_img = Input(shape=input_shape)
    # Encoder
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    encoded = MaxPooling2D((2, 2), padding='same')(x)
    # Decoder
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(encoded)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    decoded = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)
    autoencoder = Model(input_img, decoded)
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return autoencoder


def train_autoencoder(autoencoder: Model, images: np.ndarray, epochs: int = 10, batch_size: int = 64):
    """Train the autoencoder model on the dataset."""
    print("Training autoencoder...")
    autoencoder.fit(images, images, epochs=epochs, batch_size=batch_size, shuffle=True, verbose=2)


def display_reconstructions(autoencoder: Model, images: np.ndarray, n: int = 5):
    """Display a few original and reconstructed images for comparison."""
    decoded_imgs = autoencoder.predict(images[:n])
    plt.figure(figsize=(10, 4))
    for i in range(n):
        # Original
        plt.subplot(2, n, i + 1)
        plt.imshow(images[i])
        plt.axis('off')
        # Reconstructed
        plt.subplot(2, n, i + 1 + n)
        plt.imshow(decoded_imgs[i])
        plt.axis('off')
    plt.suptitle("Original vs Reconstructed Images")
    plt.show()


def main() -> None:
    images = load_data()
    # Train K‑Means model
    kmeans = train_kmeans(images, n_clusters=10)
    # Train Autoencoder
    autoencoder = build_autoencoder(input_shape=images.shape[1:])
    train_autoencoder(autoencoder, images, epochs=5)  # fewer epochs for demo
    display_reconstructions(autoencoder, images)


if __name__ == '__main__':
    main()