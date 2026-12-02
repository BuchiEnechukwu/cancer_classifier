"""Train a convolutional neural network for multiclass image classification."""
import hashlib
import json
import platform
from datetime import datetime, timezone

import joblib
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from settings import (RESULTS_DIR, IMAGE_SIZE, SEED, EPOCHS, BATCH_SIZE,
                      LEARNING_RATE, load_images)


def main():
    audit_dir = RESULTS_DIR / 'data_audit'
    audit = json.loads((audit_dir / 'summary.json').read_text())
    if not audit['ready_for_training']:
        raise SystemExit('Resolve the class conflicts or empty classes in the audit first.')
    manifest = pd.read_csv(audit_dir / 'manifest.csv')
    classes = audit['class_names']
    output = RESULTS_DIR / 'retrained_cnn'
    if output.exists():
        raise SystemExit('Training results already exist. Move them aside before a new run.')
    output.mkdir()
    keras.utils.set_random_seed(SEED)

    train = load_images(manifest, 'train', classes, shuffle=True)
    validation = load_images(manifest, 'val', classes, shuffle=False)

    # Two convolution blocks extract features before the dense classifier.
    model = keras.Sequential([
        keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
        keras.layers.Conv2D(32, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(len(classes), activation='softmax'),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy', metrics=['accuracy'], jit_compile=False,
    )
    model.summary()
    with (output / 'model_summary.txt').open('w') as handle:
        model.summary(print_fn=lambda line: handle.write(line + '\n'))
    (output / 'architecture.json').write_text(model.to_json(indent=2))
    joblib.dump(train.class_indices, output / 'label_encoder.pkl')
    settings = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'experiment': 'CNN training from random initial weights.',
        'python': platform.python_version(), 'tensorflow': tf.__version__,
        'keras': keras.__version__, 'devices': [str(d) for d in tf.config.list_physical_devices()],
        'image_size': IMAGE_SIZE, 'batch_size': BATCH_SIZE, 'seed': SEED,
        'maximum_epochs': EPOCHS, 'learning_rate': LEARNING_RATE,
        'training_images': train.samples, 'validation_images': validation.samples,
        'manifest_sha256': hashlib.sha256((audit_dir / 'manifest.csv').read_bytes()).hexdigest(),
        'class_indices': train.class_indices,
        'preprocessing': 'RGB conversion, bicubic resize to 128 x 128, float32 / 255.',
        'augmentation': 'None.',
        'checkpoint_selection': 'Lowest validation loss; test set never used for selection.',
        'patient_level_separation': 'Unknown; see data audit.',
    }
    (output / 'run_settings.json').write_text(json.dumps(settings, indent=2))
    # These callbacks preserve the best model, record every epoch and stop stalled runs.
    callbacks = [
        keras.callbacks.ModelCheckpoint(output / 'cancer_classifier_model.keras',
                                        monitor='val_loss', save_best_only=True, verbose=1),
        keras.callbacks.CSVLogger(output / 'training_history.csv'),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        keras.callbacks.TerminateOnNaN(),
    ]
    history = model.fit(train, validation_data=validation, epochs=EPOCHS,
                        callbacks=callbacks, verbose=2)
    (output / 'training_history.json').write_text(json.dumps(history.history, indent=2))
    settings['completed_utc'] = datetime.now(timezone.utc).isoformat()
    settings['epochs_completed'] = len(history.history['loss'])
    settings['best_epoch'] = min(range(len(history.history['val_loss'])),
                                 key=lambda i: history.history['val_loss'][i]) + 1
    (output / 'run_settings.json').write_text(json.dumps(settings, indent=2))
    print('Training complete. Run 03_evaluate.py next.', flush=True)


if __name__ == '__main__':
    main()
