# Cancer Image Classification

A TensorFlow/Keras workflow for auditing image datasets, training a convolutional neural network, and evaluating multiclass predictions. The scripts cover model training and evaluation; the existing application is maintained separately.

## Dataset structure

Organise images into class folders with the same class names in each split:

```text
data/
  train/
    class_a/
    class_b/
  val/
    class_a/
    class_b/
  test/
    class_a/
    class_b/
```

Set `DATA_DIR` in `settings.py` to use a different dataset location. Image files must be readable from that location. Supported formats are JPEG, PNG, BMP and TIFF. Data and generated models are excluded from version control.

## Setup and execution

Use Python 3.11–3.13 and a platform supported by TensorFlow 2.20. Create and activate a Python environment, then run:

```sh
python -m pip install -r requirements.txt
python run_all.py
```

Each stage can also be run separately:

| Script | Purpose |
|---|---|
| `01_audit_data.py` | Decode images, check class folders, identify exact duplicates, and save a split manifest. |
| `02_train.py` | Define, compile and train the CNN; save the best validation checkpoint and epoch history. |
| `03_evaluate.py` | Evaluate test images and save aggregate metrics, per-class results and predictions. |
| `04_make_charts.py` | Generate training curves, confusion matrices and per-class F1 charts. |

`settings.py` contains the dataset path, image size, batch size, seed, maximum epochs and learning rate. Completed result folders are protected against overwriting. Before starting a new experiment, archive the previous results or choose another `RESULTS_DIR`.

## Model

Images are converted to RGB, resized to 128 × 128 using bicubic interpolation, and scaled by dividing pixel values by 255.

The network uses two 3 × 3 ReLU convolution layers with 32 and 64 filters, each followed by 2 × 2 max pooling. A flatten layer feeds a 128-unit ReLU dense layer, dropout of 0.5, and a softmax output with one unit per class.

Training uses Adam with a learning rate of 0.001, categorical cross-entropy, a batch size of 32 and seed 42. It runs for up to 20 epochs, with early stopping after three epochs without improved validation loss. The checkpoint with the lowest validation loss is retained. No image augmentation is applied. Test images are used only for final evaluation.

## Data checks and evaluation

The audit records file hashes, decoded-pixel hashes and class counts. Identical decoded images are retained once, in training → validation → test order. Exclusions are recorded in the manifest; source images are not changed. Conflicting labels for identical pixels or a class with no remaining images block training.

Evaluation saves accuracy, categorical cross-entropy, macro precision/recall/F1, weighted F1, per-class precision/recall/F1, a confusion matrix and per-image predictions. A metric with a zero denominator is reported as zero. Confusion-matrix rows represent actual classes and columns represent predicted classes.

Outputs are written to `results/`, including the split manifest, class counts, `.keras` model, label mapping, architecture, run settings, training history, evaluation tables and charts.

To evaluate a pre-existing model, place `cancer_classifier_model.keras` and its corresponding `label_encoder.pkl` in `models/`, or edit `ORIGINAL_MODEL` in `settings.py`, then run:

```sh
python 03_evaluate.py --original
```

## Experiment status and limitations

This implementation reproduces the architecture and compilation settings recovered from an existing saved model. The original training history and evaluation reports were unavailable. The scripts have passed a software integration check on synthetic images; full-dataset performance results have not yet been established for this implementation.

Existing split folders are retained. Their original source, splitting method and patient/slide separation have not been verified. Exact-duplicate checks do not identify all related crops, augmentations or images from the same patient. Evaluation therefore describes image-level performance on the supplied split and does not establish performance on independent patients.
