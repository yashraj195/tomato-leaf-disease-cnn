# Tomato Leaf Disease Classification using a CNN

A Convolutional Neural Network (CNN) built with TensorFlow/Keras that looks at a photo of a tomato leaf and predicts whether it is **healthy** or has one of **nine diseases**.

## Overview

The notebook loads the leaf images straight from folders, trains a compact CNN with data augmentation, batch normalization and early stopping, and evaluates it on a separate test set that was never used during training. The model reaches **80.4% test accuracy** on 10 classes with only about 112,000 parameters.

## Dataset

- **Source:** tomato leaf images with class names matching the PlantVillage dataset (see [data/README.md](data/README.md)).
- **Training folder:** 10,000 images, split 90/10 into **9,000 for training** and **1,000 for validation** (`validation_split=0.1`, `seed=42`).
- **Test folder:** 1,000 images, used only for the final evaluation.
- The classes are perfectly balanced: 1,000 training and 100 test images per class.

| Class | Disease |
|---|---|
| Tomato___Bacterial_spot | Bacterial spot |
| Tomato___Early_blight | Early blight |
| Tomato___Late_blight | Late blight |
| Tomato___Leaf_Mold | Leaf mold |
| Tomato___Septoria_leaf_spot | Septoria leaf spot |
| Tomato___Spider_mites Two-spotted_spider_mite | Spider mites (two-spotted) |
| Tomato___Target_Spot | Target spot |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | Yellow leaf curl virus |
| Tomato___Tomato_mosaic_virus | Mosaic virus |
| Tomato___healthy | Healthy leaf |

## Workflow

1. **Check the data:** list the classes and count the images in each folder.
2. **Load the images** with `tf.keras.utils.image_dataset_from_directory` (224 × 224, batch size 32) and `prefetch` them for speed.
3. **Build the CNN:**
   - Augmentation (training only): `RandomFlip` (horizontal and vertical), `RandomRotation(0.1)`, `RandomZoom(0.1)`
   - `Rescaling(1/255)`
   - 3 × [Conv2D (32, 64, 128 filters, 3×3, ReLU) → BatchNormalization → MaxPooling]
   - `GlobalAveragePooling2D` → Dropout 0.4 → Dense 128 (ReLU) → Dense 10 (softmax)
   - 111,946 parameters in total
4. **Train:** Adam optimizer, `sparse_categorical_crossentropy` loss, up to 30 epochs, with `EarlyStopping` (patience 4, restores the best weights) and `ReduceLROnPlateau`.
5. **Evaluate** on the validation set and on the separate test set, with a per-class report and a confusion matrix.
6. **Show sample predictions** from the test set with actual class, predicted class and confidence.
7. **Save** the model as `tomato_cnn.keras`.

## Results

| Set | Images | Accuracy | Loss |
|---|---|---|---|
| Validation (10% of the training folder) | 1,000 | 79.6% | 0.599 |
| **Test (separate folder)** | 1,000 | **80.4%** | 0.602 |

Random guessing across 10 classes would give 10%.

Training stopped after 9 epochs, and the weights from epoch 5 (lowest validation loss) were restored:

| Epoch | Train accuracy | Validation accuracy | Validation loss |
|---|---|---|---|
| 1 | 66.8% | 13.0% | 4.93 |
| 5 (best) | 88.6% | 79.6% | 0.599 |
| 9 | 92.2% | 76.9% | 0.777 |

Per-class results on the test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Bacterial spot | 0.95 | 0.73 | 0.82 |
| Early blight | 0.79 | 0.85 | 0.82 |
| Late blight | 0.96 | 0.54 | 0.69 |
| Leaf mold | 0.93 | 0.79 | 0.85 |
| Septoria leaf spot | 0.71 | 0.81 | 0.76 |
| Spider mites | 0.89 | 0.49 | 0.63 |
| Target spot | 0.75 | 0.90 | 0.82 |
| Yellow leaf curl virus | 0.73 | 0.94 | 0.82 |
| Mosaic virus | 0.77 | 1.00 | 0.87 |
| Healthy | 0.77 | 0.99 | 0.87 |
| **Macro average** | **0.83** | **0.80** | **0.80** |

Key takeaways:
- **Weakest classes:** Late blight (recall 0.54) and Spider mites (recall 0.49) are often missed. Mosaic virus, Healthy and Yellow leaf curl virus have recall above 0.94 but lower precision, which means the model tends to assign uncertain leaves to those classes.
- **Unstable validation:** in the first seven epochs the validation accuracy swung between 13% and 80% while training accuracy rose steadily. Early stopping and restoring the best weights kept the final result reliable, but the training itself is noisy.
- **Evaluation is honest:** the test set is separate from training and validation, so the 80.4% is a fair estimate of how the model does on unseen images from the same dataset.

### Background: the first version

An earlier version of this project (two convolution layers, `Flatten` plus a large dense layer, 23.9 million parameters, 3 epochs, no augmentation) reached 81.6% on the same 1,000 images and overfitted: training accuracy was 93% while validation loss was rising. The current version reaches a similar accuracy (80.4%) with about **200 times fewer parameters** and a cleaner evaluation, but it has not improved accuracy yet.

## Tech Stack

Python 3 · TensorFlow / Keras · scikit-learn · NumPy · Matplotlib · Jupyter / Google Colab (GPU)

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/yashraj195/tomato-leaf-disease-cnn.git
cd tomato-leaf-disease-cnn

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/ (see data/README.md)

# 5. Launch the notebook
jupyter notebook notebooks/CNN_tomato_classification.ipynb
```

> **Note:** The notebook was written in Google Colab (GPU) and reads the images from Google Drive
> (`/content/drive/MyDrive/CNN_Tomato_Classification/tomato/train` and `.../val`). To run it locally, change the two paths to
> `../data/train` and `../data/val`, and remove the `%cd` cell. A GPU is recommended.

## Project Structure

```
tomato-leaf-disease-cnn/
├── notebooks/
│   └── CNN_tomato_classification.ipynb
├── data/
│   └── README.md          # how to get and place the images
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- **Use transfer learning** (MobileNetV2, EfficientNetB0 or ResNet50 pretrained on ImageNet). A 112,000-parameter network trained from scratch is small for 10 similar-looking leaf diseases, and pretrained features usually give a clear gain.
- **Stabilise training.** Lower the starting learning rate (for example `Adam(3e-4)`), or add a short warm-up, to reduce the large swings in validation accuracy.
- **Look at the Late blight and Spider mites errors.** Use the confusion matrix to see which classes they are mistaken for, and check those images by eye.
- **Compare with and without augmentation** to measure how much each layer helps; vertical flips and rotation may not suit every disease pattern.
- **Add a single-image prediction function** that prints the top-3 classes with confidence, so the model can be tried on a new leaf photo. Photos from a real field may be harder than the dataset images.
- **Tidy the notebook:** `cv2` and `random` are imported but unused, and the `%cd` cell is only needed for saving to Drive.

## Author

**Yash Raj**: [GitHub](https://github.com/yashraj195)
