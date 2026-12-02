"""Evaluate the new CNN, or the original saved model, on the audited test images."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from settings import RESULTS_DIR, ORIGINAL_MODEL, load_images


def evaluate(original=False):
    audit_dir = RESULTS_DIR / 'data_audit'
    audit = json.loads((audit_dir / 'summary.json').read_text())
    if not audit['ready_for_training']:
        raise SystemExit('Resolve the audit issues before evaluation.')
    manifest = pd.read_csv(audit_dir / 'manifest.csv')
    classes = audit['class_names']
    if original:
        model_path = ORIGINAL_MODEL
        label_path = ORIGINAL_MODEL.parent / 'label_encoder.pkl'
        output = RESULTS_DIR / 'original_model_evaluation'
    else:
        model_path = RESULTS_DIR / 'retrained_cnn/cancer_classifier_model.keras'
        label_path = model_path.parent / 'label_encoder.pkl'
        output = RESULTS_DIR / 'retrained_cnn_evaluation'
    if output.exists():
        raise SystemExit('Evaluation already exists. Move it aside before rerunning.')
    labels = joblib.load(label_path)
    expected_labels = {name: i for i, name in enumerate(classes)}
    if labels != expected_labels:
        raise SystemExit('Model labels do not match the audited class order.')
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[1:] != (128, 128, 3) or model.output_shape[-1] != len(classes):
        raise SystemExit('Unexpected model input or output shape.')
    output.mkdir()
    test = load_images(manifest, 'test', classes, shuffle=False)
    probabilities = model.predict(test, verbose=1)
    if not np.isfinite(probabilities).all():
        raise SystemExit('Model produced non-finite predictions.')
    truth = np.asarray(test.classes)
    predicted = probabilities.argmax(axis=1)
    np.save(output / 'probabilities.npy', probabilities)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    # Rows = actual class, columns = predicted class.
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(output / 'confusion_matrix.csv')
    reports = []
    for i, name in enumerate(classes):
        true_positive = int(matrix[i, i])
        support = int(matrix[i].sum())
        predicted_count = int(matrix[:, i].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        reports.append(dict(class_name=name, precision=precision, recall=recall,
                            f1_score=f1, support=support))
    pd.DataFrame(reports).to_csv(output / 'classification_report.csv', index=False)
    accuracy = float(np.mean(truth == predicted))
    loss = float(-np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-7, 1)).mean())
    metrics = {
        'evaluated_utc': datetime.now(timezone.utc).isoformat(),
        'model_path': str(model_path),
        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'manifest_sha256': hashlib.sha256((audit_dir / 'manifest.csv').read_bytes()).hexdigest(),
        'model_origin': 'Existing saved model; training provenance unknown' if original else 'Training from random initial weights',
        'test_images': len(truth), 'accuracy': accuracy, 'categorical_crossentropy': loss,
        'macro_precision': float(np.mean([r['precision'] for r in reports])),
        'macro_recall': float(np.mean([r['recall'] for r in reports])),
        'macro_f1': float(np.mean([r['f1_score'] for r in reports])),
        'weighted_f1': float(sum(r['f1_score'] * r['support'] for r in reports) / len(truth)),
        'zero_division_policy': 'Precision/recall/F1 set to zero when denominator is zero.',
        'limitation': 'New image-level evaluation on audited existing split. Patient independence, related augmented images and original model training membership unknown.',
    }
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    test_rows = manifest[(manifest['split'] == 'test') & manifest['included']]
    with (output / 'predictions.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['relative_path', 'actual_class', 'predicted_class', 'confidence', 'correct'])
        for path, actual, prediction, prob in zip(test_rows['relative_path'], truth, predicted, probabilities):
            writer.writerow([path, classes[actual], classes[prediction], float(prob[prediction]), actual == prediction])
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', action='store_true', help='Evaluate the existing model instead of the newly trained CNN.')
    args = parser.parse_args()
    evaluate(original=args.original)
