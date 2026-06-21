# Noisy Image Classification Project

This project cleans a small noisy image dataset, expands the training data with augmentation, trains a grayscale CNN from scratch, evaluates it with cross-validation, and provides a GUI for testing external RGB or grayscale images.

## Dataset

Expected layout:

```text
dataset/
  animals/
    train/
    test/
  people/
    train/
    test/
```

The current dataset contains two classes: `animals` and `people`. Most files are already grayscale, but the pipeline accepts RGB inputs and converts them to grayscale before processing.

### Improving External Image Accuracy

If the GUI is wrong on normal outside photos, synthetic augmentation is not enough. Augmentation makes more versions of the same small noisy images, but it does not teach the model what clean portraits, dogs, elephants, horses, cats, or web photos look like.

Add real outside images here:

```text
extra_images/
  animals/
  people/
```

Images placed in those folders are automatically cleaned and added to the training set when you run `src/clean_dataset.py`. Add at least 100-200 real images per class if possible. Use varied examples:

- `people`: close-up portraits, full body, groups, different lighting, different backgrounds.
- `animals`: dogs, cats, horses, elephants, birds, close-ups, full body, different backgrounds.

Then rerun the full pipeline:

```bash
.venv/bin/python src/clean_dataset.py
.venv/bin/python src/augment_dataset.py
.venv/bin/python src/train.py
.venv/bin/python src/gui.py
```

## Image Processing Pipeline

The cleaning stage saves high-resolution processed grayscale images in `outputs/clean_dataset`.

Processing steps:

1. RGB to grayscale conversion.
2. Infer Gaussian noise strength from filenames such as `Noise10`, `Noise13`, `Noise16`, and `Noise20`.
3. Non-local means denoising with OpenCV `fastNlMeansDenoising`, using a lower `h` for sharper low-noise images and higher `h` for stronger noise.
4. Bilateral filtering to reduce remaining small noise while preserving object edges.
5. CLAHE local contrast enhancement.
6. Unsharp masking after denoising to restore visible details without using a pretrained model.
7. High-resolution grayscale output for visual inspection. Small source images are upscaled to at least `768px` on the long edge with Lanczos resampling, so the clean dataset is easier to inspect.
8. Resize/pad to `160x160` only inside the model loader and prediction pipeline.

The augmentation stage saves a larger dataset in `outputs/augmented_dataset`. It keeps all cleaned images and adds augmented training images using flips, rotations, zoom/crop, brightness, and contrast changes.

## Setup

```bash
cd "/Users/mariammohamed/Documents/uni/sem8/image processing/project"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

Clean the noisy photos:

```bash
.venv/bin/python src/clean_dataset.py
```

Create augmented training data:

```bash
.venv/bin/python src/augment_dataset.py
```

Train and evaluate the CNN:

```bash
.venv/bin/python src/train.py
```

If TensorFlow is not available on the examiner machine, or if the local runtime stops TensorFlow training, generate a backup set of metrics and a GUI-compatible fallback classifier:

```bash
.venv/bin/python src/evaluate_features.py
```

Open the GUI for an outside image:

```bash
.venv/bin/python src/gui.py
```

Classify an image from the command line:

```bash
.venv/bin/python src/predict.py "/path/to/external_image.jpg"
```

Every external image is processed first and the processed image is saved in:

```text
outputs/external_processed/
```

The default predictor uses a hybrid external-image mode: raw scratch-CNN output plus grayscale image-processing priors for portraits vs wide animal/object scenes. For debugging:

```bash
.venv/bin/python src/predict.py "/path/to/external_image.jpg" --raw-cnn
.venv/bin/python src/predict.py "/path/to/external_image.jpg" --corrected-cnn
.venv/bin/python src/predict.py "/path/to/external_image.jpg" --feature
```

## Outputs

- `outputs/clean_dataset`: cleaned grayscale photos without the original noise.
- `outputs/external_processed`: cleaned grayscale copies of external images passed to the GUI or command-line predictor.
- `outputs/augmented_dataset`: cleaned photos plus augmented training examples.
- `outputs/models/final_model.keras`: final CNN model built from scratch.
- `outputs/models/fallback_feature_model.joblib`: backup grayscale feature classifier if TensorFlow training cannot run locally.
- `outputs/reports/metrics.json`: accuracy, precision, recall, F1, confusion matrix, ROC AUC, and cross-validation results.
- `outputs/reports/fallback_metrics.json`: backup accuracy/precision/recall/F1 metrics generated without TensorFlow.
- `outputs/reports/cleaning_quality_report.csv`: per-image noise, contrast, sharpness, and quality tier used by adaptive cleaning.
- `outputs/plots`: confusion matrices, ROC curves, and training/validation curves.

## Notes For The Examiner

- The CNN is not fine-tuned from a pretrained network. It is built from convolution, pooling, batch normalization, dropout, and dense layers.
- Cross-validation is included, but the model uses dropout, L2 regularization, early stopping, and learning-rate reduction because the small augmented dataset can still overfit.
- The GUI preprocesses external RGB images with the same grayscale cleaning pipeline used during training.
