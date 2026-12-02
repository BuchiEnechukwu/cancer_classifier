"""Dataset paths and training settings."""

from pathlib import Path

# Project and dataset paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"

# trained model
ORIGINAL_MODEL = (
    PROJECT_DIR.parent / "runs" / "cancer_classifier_model.keras"
)

# Training settings
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 20
LEARNING_RATE = 0.001


def load_images(manifest, split, class_names, shuffle=False):
    """Load only the images accepted by the audit; never load everything into RAM."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    rows = manifest[
        (manifest['split'] == split) & manifest['included']
    ].copy()

    rows['filename'] = rows['relative_path'].map(
        lambda name: str(DATA_DIR / name)
    )

    generator = ImageDataGenerator(rescale=1.0 / 255)

    images = generator.flow_from_dataframe(
        rows,
        x_col='filename',
        y_col='class_name',
        classes=class_names,
        target_size=IMAGE_SIZE,
        color_mode='rgb',
        class_mode='categorical',
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
        interpolation='bicubic',
        validate_filenames=True,
    )

    if images.samples != len(rows):
        raise ValueError(
            f'Some {split} images are missing. '
            'Run a new audit before continuing.'
        )

    return images