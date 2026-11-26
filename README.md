# Eye Disease CNN Assignment

This project trains one shared CNN on the 10 original eye-image classes and
COCO non-eye images. A retinal upload always gets its single highest-scoring
class; a low score alone does not suppress the prediction. A second output
distinguishes retinal from non-eye images. The current training data does not
let the model reliably identify an unseen retinal condition as outside the ten
classes. The custom Flask app is for education only; it is not a medical device
and must not be used to diagnose or rule out a condition.

## 1. Install a TensorFlow-compatible Python and select the notebook kernel

The notebook currently records Python 3.15, which is not the version used for
this setup. TensorFlow's current pip installation guide lists Python 3.9–3.12
for supported installations. On Windows, use 64-bit Python 3.12 and run
TensorFlow on the CPU. Native-Windows TensorFlow GPU support ended after 2.10;
GPU training with newer TensorFlow requires WSL2.

1. Install the latest 64-bit Python 3.12 release from
   [python.org/downloads/windows](https://www.python.org/downloads/windows/).
   Enable the Python Launcher option if offered.
2. Open a new VS Code terminal in this project folder and check that Python 3.12
   is available:

   ```powershell
   py -0p
   ```

3. Install dependencies directly into Python 3.12. This project does not require
   a virtual environment:

   ```powershell
   py -3.12 -m pip install --upgrade pip
   py -3.12 -m pip install -r .\requirements.txt
   ```

4. In VS Code, open `eye_disease_cnn.ipynb`, choose **Select Kernel** in the
   top-right, and select the installed Python 3.12 interpreter. If it does not
   appear in the kernel list, register it:

   ```powershell
   py -3.12 -m ipykernel install --user --name eye-disease-cnn --display-name "Python (Eye Disease CNN)"
   ```

5. Restart the notebook kernel, then verify the environment in a notebook cell:

   ```python
   import sys
   import tensorflow as tf

   print(sys.executable)
   print(tf.__version__)
   print(tf.config.list_physical_devices())
   ```

   The executable path should point to Python 3.12, and the TensorFlow version
   should be `2.20.0`. CPU execution is expected on native Windows.

## 2. Check the dataset and class balance

Keep the original data in this layout (one image class per direct child folder):

```text
Original Dataset/
  Central Serous Chorioretinopathy [Color Fundus]/
  Diabetic Retinopathy/
  Disc Edema/
  Glaucoma/
  Healthy/
  Macular Scar/
  Myopia/
  Pterygium/
  Retinal Detachment/
  Retinitis Pigmentosa/
```

Training checks the folder structure and reports per-class split counts. The current
workspace contains 5,335 images in 10 classes, with only 17 Pterygium images.
That small class will make its validation and test metrics especially
uncertain, even with stratification.

The workspace also has an `Augmented Dataset` folder with the same ten class
folders and about 16,242 images. These are augmented variants of images in the
original collection, not an independent clinical dataset. Training first splits
the original images, then uses perceptual hashes to keep augmented variants of
validation/test images out of training. Validation and test metrics continue to
use only the untouched original images.

COCO is required for the retinal/non-eye output. Keep its images here:

```text
COCO/
  val2017/
```

To improve rejection of confusing non-eye images, optionally add labeled-as-
non-eye examples that the app has mistaken for retinas (for example moon or
circular-object photos) here:

```text
Hard Negative Dataset/
  moon/
  circles/
```

The folder names are only for organization; all images under this directory
are treated as non-eye. Add only images you have permission to use. The
training script splits these examples with COCO and reports them separately.

Download and extract the [COCO 2017 validation images](https://images.cocodataset.org/zips/val2017.zip)
to `COCO\val2017`. These images are used as examples of non-eye images; no COCO
annotation file is required. Respect the source dataset's image terms and do
not redistribute its images.

The training script accepts JPG, JPEG, PNG, and BMP files. It creates
reproducible train/validation/test splits, and the held-out test split is not
used to fit the model. The disease output contains only the 10 classes from
`Original Dataset`; it cannot name conditions outside those labels.

## 3. Train the CNN

From a terminal opened in the project folder:

```powershell
py -3.12 .\train.py
```

The script uses one MobileNetV2 backbone with a 10-class softmax output and a
retinal/non-eye output. Softmax plus top-class-only inference prevents multiple
disease labels for a single upload. Training uses class-balanced disease loss,
image augmentation (brightness, contrast, translation, rotation, and zoom),
safe augmented original images when `Augmented Dataset` is present, a frozen-
backbone phase, and low-learning-rate fine-tuning. The only inference threshold
is for the separate retinal/non-eye output; disease scores never suppress the
highest-scoring class. The optional `Hard Negative Dataset` helps teach the
eye/non-eye output about specific confusing objects; COCO alone cannot
represent every non-retinal image. Training time depends on CPU performance
and dataset size. Early stopping and validation-loss checkpointing limit
unhelpful extra epochs.

When training finishes, it creates or refreshes:

```text
models/eye_cnn.keras
class_names.json
models/prediction_thresholds.json
reports/test_metrics.json
reports/classification_report.txt
reports/confusion_matrix.csv
reports/training_curves.png
reports/training_history.json
```

The classification report lists per-class precision, recall, and F1-score.
`test_metrics.json` records single-label disease metrics on retinal test images
and eye/non-eye detection metrics on all held-out test images. In a notebook, the training step runs the
same script using the notebook's selected Python interpreter.
`training_curves.png` plots training and validation disease-class accuracy,
eye/non-eye accuracy, and combined loss by epoch.
`training_history.json` stores the values used to make the chart. Both are
generated at the end of training; run training again for a new training run's
curves. The app's **Model evaluation** page shows these curves, overall held-out
test metrics, per-label precision/recall/F1, and per-label true/false counts.

The previous scores belong to older model versions and are not directly
comparable. Review the new per-class and eye/non-eye results after training;
performance is not guaranteed on every camera, population, or kind of image.

## 4. Run the application checks

After dependencies are installed, run the focused Flask checks:

```powershell
py -3.12 -m unittest discover -s tests
```

These exercise predictions for retinal and non-eye inputs using a test double,
the evaluation page, and rejection of an unsupported file extension without
requiring a trained model.

## 5. Review the educational descriptions

`eye_descriptions.json` supplies the general description and possible signs
displayed for each predicted class. It is educational text, not individualized
medical guidance. The “Healthy” description explicitly explains that a model
result cannot establish that an eye is healthy.

## 6. Start the Flask application

Train the model first, then run:

```powershell
py -3.12 .\app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Upload a JPG, JPEG, PNG,
BMP, or WEBP image smaller than 8 MB. The shared CNN uses a learned retinal vs
non-eye output instead of image-similarity rejection. For a retinal image the
app always shows its highest-scoring one of the ten classes, even when that
score is low. A low score is not treated as proof that the image is outside
the classes. With only the ten known retinal classes and COCO non-eye images,
the model cannot reliably warn that a retinal image shows a condition outside
those ten; that requires representative labeled retinal examples from outside
the classes and dedicated validation. The model can still confuse classes or
mistake objects unlike its training examples for retinas. Add such
non-retinal false-positive examples under `Hard Negative Dataset` and retrain.
The displayed scores are model outputs, not probabilities of medical
diagnoses.

## Important limitations

- The dataset and model have not been clinically validated. Dataset labels,
  image quality, class imbalance, and train/test similarity can all affect
  results.
- The original-folder split is image-level. Camera/source-level independence is
  not guaranteed by the test split.
- A prediction, including “Healthy,” is not a diagnosis or a reason to delay
  professional care. Sudden vision changes need urgent assessment.
