# Eye Disease CNN Project — Checklist & Rubric Answers

This document maps every item from the assignment **Task Requirements** and **Assessment Rubric (30 Marks / 100%)** directly to the implemented code, datasets, metrics, and deployment files in this repository.

---

## Part 1: Task Requirements (Overview)

| Requirement | Answer & Implementation Evidence |
| :--- | :--- |
| **1. Problem Domain** | **Image Classification / Recognition** — Multi-task eye image analysis: (a) 10-class eye disease classification (`disease_labels`) and (b) binary retinal/eye vs. non-eye image detection (`eye_image`). |
| **2. Dataset Selection** | Three datasets are integrated in the workspace:<br>• **`Original Dataset/`**: `5,335` eye images across `10` classes<br>• **`Augmented Dataset/`**: `16,242` pre-augmented variants (filtered against validation/test leakage)<br>• **`COCO/val2017/`**: `5,000` non-eye everyday images for negative eye-detection training |
| **3. Model Development** | **Convolutional Neural Network (CNN)** implemented in **TensorFlow `2.20.0`** using a pretrained `MobileNetV2` backbone (`train.py` → `build_model`) with dual heads (`softmax` for 10 disease classes, `sigmoid` for eye vs. non-eye). |
| **4. Evaluation Metrics** | **Accuracy, Weighted & Macro Precision, Weighted & Macro Recall, Weighted & Macro F1-score, per-class Confusion Matrix counts (`TP`, `FP`, `FN`, `TN`), and binary eye/non-eye metrics** — saved in `reports/` (`test_metrics.json`, `classification_report.txt`, `confusion_matrix.csv`, `training_curves.png`, `training_history.json`). |
| **5. Deployment** | **Flask web application** (`app.py`, `templates/index.html`, `templates/evaluation.html`, `static/style.css`) supporting image upload validation, 7-view Test-Time Augmentation (TTA), unknown-disease warning (`ood_threshold`), educational condition notes (`eye_descriptions.json`), and a live `/evaluation` dashboard. Also documented interactively in `eye_disease_cnn.ipynb`. |

---

## Part 2: Detailed Rubric Answers (30 Marks)

### Section A — Apply Data Preprocessing (30% Weightage)

#### 1. The environment is properly configured according to specific functionalities. Functionalities are specified. *(1.5 Marks)*
* **Status:** **Yes**
* **Answer:**
  * Dependencies and supported versions are explicitly specified in `requirements.txt`:
    * `tensorflow==2.20.0` (CNN building, training, and inference)
    * `Flask>=3.1,<4` (web deployment)
    * `scikit-learn>=1.6,<2` (stratified splitting and classification metrics)
    * `Pillow>=11,<13` (image validation, EXIF orientation, resizing, perceptual hashing)
    * `numpy>=1.26,<2.2` (array manipulation and threshold calibration)
    * `matplotlib>=3.9,<4` (training curves plotting)
    * `ipykernel>=6.29,<7` (Jupyter Notebook kernel support)
  * Functional boundaries, setup instructions, and medical disclaimers are specified in `README.md` and `eye_descriptions.json`.

#### 2. The environment is configured. *(1.5 Marks)*
* **Status:** **Yes**
* **Answer:**
  * Configured with **Python 3.12 (`3.12.10`)** and **TensorFlow `2.20.0`** (`C:\Users\mucyo\AppData\Local\Programs\Python\Python312\python.exe`), verified on Windows CPU.
  * All `15` automated unit tests (`unittest discover tests -v`) and all notebook cells (`eye_disease_cnn.ipynb`) execute cleanly under this environment.

#### 3. The data is properly acquired based on the problem requirements. Data are acquired from the given data source. *(3 Marks)*
* **Status:** **Yes**
* **Answer:**
  * **Eye Disease Dataset (`Original Dataset/`)** — `5,335` images across `10` classes:
    * Diabetic Retinopathy: `1,509`
    * Glaucoma: `1,349`
    * Healthy: `1,024`
    * Myopia: `500`
    * Macular Scar: `444`
    * Retinitis Pigmentosa: `139`
    * Disc Edema: `127`
    * Retinal Detachment: `125`
    * Central Serous Chorioretinopathy [Color Fundus]: `101`
    * Pterygium: `17`
  * **Augmented Eye Dataset (`Augmented Dataset/`)** — `16,242` images matching the same 10 classes.
  * **Non-Eye Negative Dataset (`COCO/val2017/`)** — `5,000` everyday images collected via `public_data.py` (`collect_non_eye_samples`).
  * Supports an optional `Hard Negative Dataset/` folder for extra non-eye edge cases (`train.py` → `HARD_NEGATIVE_DIR`).

#### 4. Data is appropriately pre-processed to obtain a dataset according to the intended model. Data are pre-processed. *(3 Marks)*
* **Status:** **Yes**
* **Answer:**
  * **Format & Dimension Standardisation:** Decodes JPG/JPEG/PNG/BMP/WEBP images into 3-channel RGB (`channels=3`), applies EXIF orientation correction (`ImageOps.exif_transpose` in `app.py`), and resizes to `(224, 224)`.
  * **Model Input Scaling:** Scales pixel values to `[-1, 1]` using `tf.keras.applications.mobilenet_v2.preprocess_input`.
  * **Stratified 70 / 15 / 15 Splitting:** `train.py` (`split_dataset`) performs reproducible stratified splitting (`SEED = 42`, `VALIDATION_FRACTION = 0.15`, `TEST_FRACTION = 0.15`) on `Original Dataset`, and grouped splitting (`split_grouped_samples`) on non-eye samples.
  * **Data Leakage Prevention (Perceptual Hashing):** `collect_augmented_training_data` computes 64-bit DCT perceptual hashes (`_perceptual_hash`, `_transformed_perceptual_hashes` across 0°/90°/180°/270° rotations and flips) and excludes any augmented image within Hamming distance `<= 16` (`AUGMENTED_DUPLICATE_DISTANCE = 16`) of validation or test images.
  * **Class Imbalance Handling:** Oversamples underrepresented training classes to at least `MIN_TRAIN_SAMPLES_PER_CLASS = 250` (`SEED = 42`) and applies square-root smoothed inverse-frequency sample weights (`disease_sample_weights`) during training.
  * **On-the-Fly Data Augmentation:** `data_augmentation` sequential block applies `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.18)`, `RandomZoom(0.20)`, `RandomTranslation(0.10, 0.10, fill_mode="reflect")`, `RandomBrightness(0.30, value_range=(0, 255))`, `RandomContrast(0.35)`, plus `GaussianNoise(0.06)` in `[-1, 1]` space.

---

### Section B — Apply Deep Learning Algorithms (50% Weightage)

#### 5. The features are properly engineered based on data analysis requirements. Data features are engineered / Model features are engineered. *(3 Marks)*
* **Status:** **Yes**
* **Answer:**
  * **Transfer Learning Feature Extraction:** Uses ImageNet-pretrained `MobileNetV2` (`include_top=False`, `weights="imagenet"`, layer `mobilenetv2_backbone`) followed by `GlobalAveragePooling2D()` to extract 1,280-dimensional visual representations.
  * **Task-Specific Projection Head:** Adds a dedicated `disease_projection` `Dense(256, activation="relu", kernel_regularizer=l2(1e-4))` + `BatchNormalization` (`disease_bn`) + `Dropout(0.4)` branch for disease discrimination, separating subtle retinal textures while leaving the `eye_image` branch lightweight.
  * **Inference-Time Feature Stability:** `app.py` (`_tta_predict`) runs 7-view Test-Time Augmentation (original, horizontal flip, vertical flip, 90° & 270° rotations, 1.15× brighter, 0.85× darker) and computes normalised prediction entropy (`_normalised_entropy`).

#### 6. DL learning algorithms are properly selected based on the dataset and problem requirements. Machine learning models to be used are identified. *(1.5 Marks)*
* **Status:** **Yes**
* **Answer:**
  * Selected a **shared multi-output Convolutional Neural Network (`eye_disease_mobilenetv2`)** built on **MobileNetV2**, suitable for 224×224 RGB image classification on CPU hardware:
    * **`disease_labels` head:** `Dense(10, activation="softmax")` for single-label multi-class eye disease prediction.
    * **`eye_image` head:** `Dense(1, activation="sigmoid")` for binary retinal vs. non-eye image screening.

#### 7. Model parameters are properly selected according to the algorithm. Model parameters are selected. *(1.5 Marks)*
* **Status:** **Yes**
* **Answer:**
  * **Input shape:** `(224, 224, 3)` (`IMAGE_SIZE = (224, 224)`)
  * **Batch size:** `32` (`BATCH_SIZE = 32`)
  * **Optimizer:** `Adam` (`1e-3` during frozen-backbone warmup, `1e-5` during backbone fine-tuning)
  * **Losses:**
    * `disease_labels`: `CategoricalCrossentropy(label_smoothing=0.05)` (prevents overconfident softmax probabilities on unseen/unknown diseases)
    * `eye_image`: `"binary_crossentropy"`
  * **Loss weights:** `{"disease_labels": 1.0, "eye_image": 1.0}`
  * **Regularisation:** `Dropout(0.3)` on pooled features, `Dropout(0.4)` + `L2(1e-4)` on `disease_projection`
  * **Training schedule:** `EPOCHS = 20` warmup, `FINE_TUNE_EPOCHS = 12` fine-tuning, `FINE_TUNE_LAYERS = 50` (with backbone `BatchNormalization` layers kept frozen)

#### 8. The model is correctly trained based on the algorithm and parameters. Models are trained and tested. *(6 Marks)*
* **Status:** **Yes**
* **Answer:**
  * **Two-Phase Training (`train.py` → `main`):**
    1. **Warmup Phase:** Trains classification heads with `mobilenetv2_backbone` frozen, monitored by `ModelCheckpoint(monitor="val_loss", save_best_only=True)`, `EarlyStopping(patience=5, restore_best_weights=True)`, and `ReduceLROnPlateau(factor=0.2, patience=2, min_lr=1e-6)`.
    2. **Fine-Tuning Phase:** Calls `fine_tune_top_layers` to unfreeze the top `50` layers of MobileNetV2 (keeping `BatchNormalization` frozen) and trains at `lr = 1e-5` with `EarlyStopping(patience=3)` and `ReduceLROnPlateau(factor=0.2, patience=2, min_lr=1e-7)`.
  * **Held-Out Test Evaluation:** Tested on `1,551` unseen images (`801` retinal images from `Original Dataset` + `750` non-eye images from `COCO`).

---

### Section C — Apply Model Evaluation Techniques (20% Weightage)

#### 9. Metrics are appropriately selected to measure performance accuracy according to the trained model. Metrics are selected. *(1 Mark)*
* **Status:** **Yes**
* **Answer:**
  * Selected multi-class classification metrics (**Accuracy**, **Weighted & Macro Precision**, **Weighted & Macro Recall**, **Weighted & Macro F1-score**, and per-class **TP / FP / FN / TN** confusion counts) for the 10-class disease head, and binary **Accuracy, Precision, Recall, and F1** for the eye/non-eye head.

#### 10. Metrics are implemented. *(2 Marks)*
* **Status:** **Yes**
* **Answer:**
  * Computed at the end of `train.py` using `sklearn.metrics` (`accuracy_score`, `precision_recall_fscore_support`, `classification_report`) and saved to `reports/`.
  * **Observed Test Set Results (`reports/test_metrics.json` & `reports/classification_report.txt`):**
    * **Eye vs. Non-Eye Detection (`1,551` test images):** Accuracy = **`100.0%`**, Precision = **`1.0`**, Recall = **`1.0`**, F1 = **`1.0`**
    * **10-Class Disease Classification (`801` retinal test images):**
      * Overall Accuracy: **`62.80%`** (`0.6280`)
      * Weighted Precision: **`65.34%`** (`0.6534`) | Macro Precision: **`60.75%`** (`0.6075`)
      * Weighted Recall: **`62.80%`** (`0.6280`) | Macro Recall: **`60.24%`** (`0.6024`)
      * Weighted F1-score: **`61.59%`** (`0.6159`) | Macro F1-score: **`57.29%`** (`0.5729`)
    * **Per-Class Test Breakdown (`reports/classification_report.txt` & `reports/confusion_matrix.csv`):**

| Class | Precision | Recall | F1-score | Support | TP | FP | FN | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Central Serous Chorioretinopathy [Color Fundus] | 0.17 | 0.40 | 0.24 | 15 | 6 | 29 | 9 | 757 |
| Diabetic Retinopathy | 0.88 | 0.81 | 0.84 | 227 | 183 | 26 | 44 | 548 |
| Disc Edema | 0.77 | 0.53 | 0.62 | 19 | 10 | 3 | 9 | 779 |
| Glaucoma | 0.52 | 0.74 | 0.61 | 202 | 149 | 135 | 53 | 464 |
| Healthy | 0.67 | 0.49 | 0.56 | 154 | 75 | 37 | 79 | 610 |
| Macular Scar | 0.50 | 0.06 | 0.11 | 67 | 4 | 4 | 63 | 730 |
| Myopia | 0.57 | 0.61 | 0.59 | 75 | 46 | 34 | 29 | 692 |
| Pterygium | 1.00 | 1.00 | 1.00 | 2 | 2 | 0 | 0 | 799 |
| Retinal Detachment | 0.55 | 0.63 | 0.59 | 19 | 12 | 10 | 7 | 772 |
| Retinitis Pigmentosa | 0.44 | 0.76 | 0.56 | 21 | 16 | 20 | 5 | 760 |

  * Visualized via `reports/training_curves.png` and served on the `/evaluation` web route (`templates/evaluation.html`).

#### 11. Model parameters are tuned. *(1 Mark)*
* **Status:** **Yes**
* **Answer:**
  * **Training hyperparameter tuning:** `ReduceLROnPlateau`, `EarlyStopping`, L2 regularisation (`1e-4`), `Dropout(0.3 / 0.4)`, `label_smoothing=0.05`, and 2-stage fine-tuning (`FINE_TUNE_LAYERS = 50`).
  * **Post-training threshold calibration (`select_thresholds` in `train.py` & `calibrate.py`):**
    * `eye_threshold = 0.5` (balanced sensitivity/specificity on validation set)
    * `ood_threshold = 0.22` (coupled with normalised entropy `> 0.75` in `app.py` to detect out-of-distribution / unrecognised retinal conditions)
    * `class_thresholds` calibrated per class in `models/prediction_thresholds.json` via validation F1 maximisation.

#### 12. Model is properly deployed into production using relevant deployment best practices. The selected fit model is saved. *(1 Mark)*
* **Status:** **Yes**
* **Answer:**
  * Best model weights selected by minimum `val_loss` (`ModelCheckpoint`) and saved in native Keras format at **`models/eye_cnn.keras`**.
  * Supporting runtime metadata saved alongside the model:
    * **`models/prediction_thresholds.json`** (`eye_threshold`, `ood_threshold`, `class_thresholds`)
    * **`class_names.json`** (canonical 10-class index mapping)
    * **`eye_descriptions.json`** (educational overview, signs, and disclaimers per class)

#### 13. The model is deployed to the web app. *(1 Mark)*
* **Status:** **Yes**
* **Answer:**
  * Deployed via **Flask** (`app.py`, `create_app()`), exposing:
    * **`/` (`GET`, `POST`)**: Image upload interface with strict security & input validation (extension whitelist `.jpg/.jpeg/.png/.bmp/.webp`, `8 MB` size limit, `Image.verify()`, max dimension `8192 px` check, EXIF transpose, in-memory processing with no disk persistence), 7-view TTA inference, three clear output modes (`not_eye`, `unknown_disease`, `eye` with top-3 matches and confidence bar), and medical-device disclaimers.
    * **`/evaluation`**: Displays held-out test metrics, per-class precision/recall/F1 bars, confusion counts, and `training_curves.png`.
  * **Automated Verification:** `15 / 15` unit tests pass (`tests/test_app.py`, `tests/test_public_data.py`, `tests/test_training_data.py`).

---

## Part 3: Quick Reference Commands (Without Retraining)

```powershell
# Run the 15 automated unit tests
& "C:\Users\mucyo\AppData\Local\Programs\Python\Python312\python.exe" -m unittest discover tests -v

# Start the deployed Flask web application (http://127.0.0.1:5000)
& "C:\Users\mucyo\AppData\Local\Programs\Python\Python312\python.exe" app.py
```
