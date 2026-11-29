# 🌸 U-Net Color Image Denoising (Oxford Flowers 102)

A convolutional **U-Net** built from scratch in **TensorFlow / Keras** using the Functional API to remove Gaussian noise from `128x128x3` RGB flower images while preserving fine edges and color detail via skip connections.

## 🔍 Overview
- **Dataset:** Oxford Flowers 102 (`tensorflow_datasets`), resized to `128x128x3`, normalized to `[0.0, 1.0]`, and corrupted with Gaussian noise (`noise_factor = 0.12`, clipped to `[0.0, 1.0]`)[cite: 9].
- **Architecture:** Encoder-decoder U-Net with two downsampling blocks (`32` and `64` `3x3` `Conv2D` + `MaxPooling2D`), a `128`-filter bottleneck, and symmetric upsampling blocks (`UpSampling2D`) merged with encoder feature maps via `Concatenate()` skip connections before a `3`-channel `sigmoid` output layer.
- **Training:** Compiled with `Adam` and `mse` loss over `12` epochs (`batch_size = 32`).

## 📊 Results
- **Noisy MSE:** `0.012253` $\rightarrow$ **Denoised MSE:** `0.004176` (~65.9% MSE reduction on validation/test samples).
- Skip connections retain crisp petal boundaries and vibrant RGB colors across **Noisy**, **Denoised**, and **Clean** comparisons.

## 🛠️ Tech Stack
- Python, NumPy, Matplotlib, TensorFlow / Keras, TensorFlow Datasets, Google Colab
