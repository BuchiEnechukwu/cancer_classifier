"""Turn saved training and evaluation tables into readable figures."""
import matplotlib
matplotlib.use('Agg')  # Save figures without opening a desktop window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import RESULTS_DIR


def main():
    history_path = RESULTS_DIR / 'retrained_cnn/training_history.csv'
    if history_path.exists():
        history = pd.read_csv(history_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for axis, metric, title in zip(axes, ['accuracy', 'loss'], ['Accuracy', 'Loss']):
            axis.plot(history['epoch'] + 1, history[metric], label='Training')
            axis.plot(history['epoch'] + 1, history['val_' + metric], label='Validation')
            axis.set(xlabel='Epoch', ylabel=title, title=title)
            axis.legend()
            axis.grid(alpha=0.2)
        fig.suptitle('CNN training and validation')
        fig.savefig(history_path.parent / 'training_curves.png', dpi=160)
        plt.close(fig)

    for folder in ['original_model_evaluation', 'retrained_cnn_evaluation']:
        path = RESULTS_DIR / folder / 'confusion_matrix.csv'
        if not path.exists():
            continue
        table = pd.read_csv(path, index_col=0)
        counts = table.to_numpy()
        fractions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        fig, axis = plt.subplots(figsize=(13, 12), constrained_layout=True)
        image = axis.imshow(fractions, vmin=0, vmax=1, cmap='Blues')
        axis.set_xticks(range(len(table)), table.columns, rotation=90, fontsize=8)
        axis.set_yticks(range(len(table)), table.index, fontsize=8)
        axis.set(xlabel='Predicted class', ylabel='Actual class',
                 title=folder.replace('_', ' ').title() + '\nRow-normalised confusion matrix')
        for row in range(len(table)):
            for col in range(len(table)):
                if counts[row, col]:
                    axis.text(col, row, str(counts[row, col]), ha='center', va='center',
                              fontsize=6, color='white' if fractions[row, col] > 0.55 else 'black')
        fig.colorbar(image, ax=axis, label='Fraction of actual class')
        fig.savefig(path.parent / 'confusion_matrix.png', dpi=160)
        plt.close(fig)
        report = pd.read_csv(path.parent / 'classification_report.csv')
        fig, axis = plt.subplots(figsize=(10, 9), constrained_layout=True)
        axis.barh(report['class_name'], report['f1_score'], color='#24778c')
        axis.invert_yaxis()
        axis.set(xlim=(0, 1), xlabel='F1 score', title=folder.replace('_', ' ').title() + ': per-class F1')
        fig.savefig(path.parent / 'per_class_f1.png', dpi=160)
        plt.close(fig)
    print('Charts saved beside their source result tables.')


if __name__ == '__main__':
    main()
