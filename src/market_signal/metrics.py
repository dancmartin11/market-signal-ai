"""
Score bullish or bearish predictions the same way for every model.

Macro F1 is the primary metric: it averages the F1 of each class, so a model that leans toward the
majority label (bullish, about 55% of messages) gains nothing from that lean. Accuracy, per-class
precision, recall and F1, and the confusion matrix are reported next to it.

Uncertainty comes from the bootstrap: test messages are resampled with replacement and the metric is
recomputed each time. Two models are compared on the same resamples, so the interval describes their
difference on the same messages rather than two independent spreads.
"""

# Import standard libraries
from pathlib import Path

# Import libraries for numerical work and data manipulation
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

LABELS = ('bearish', 'bullish')


def score(y_true: pd.Series, y_pred: pd.Series, *, labels: tuple[str, ...] = LABELS) -> dict:
    """
    Return the headline metrics for one set of predictions.

    Args:
        y_true: True labels.
        y_pred: Predicted labels, aligned with y_true.
        labels: Class names in reporting order.
    Returns:
        Dictionary with macro_f1, accuracy, and precision, recall and f1 for each class.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels = list(labels), average = None, zero_division = 0)
    metrics = {
        'n': len(y_true),
        'macro_f1': f1_score(y_true, y_pred, labels = list(labels), average = 'macro', zero_division = 0),
        'accuracy': accuracy_score(y_true, y_pred),
        }
    for index, label in enumerate(labels):
        metrics[f'precision_{label}'] = precision[index]
        metrics[f'recall_{label}'] = recall[index]
        metrics[f'f1_{label}'] = f1[index]

    return metrics


def confusion_frame(y_true: pd.Series, y_pred: pd.Series, *, labels: tuple[str, ...] = LABELS) -> pd.DataFrame:
    """
    Return the confusion matrix with true labels as rows and predictions as columns.
    """
    matrix = confusion_matrix(y_true, y_pred, labels = list(labels))

    return pd.DataFrame(matrix, index = [f'true {label}' for label in labels], columns = [f'pred {label}' for label in labels])


def bootstrap_indices(n: int, *, n_resamples: int = 1000, seed: int = 0) -> np.ndarray:
    """
    Return an (n_resamples, n) array of row indices drawn with replacement.

    Sharing one array between models makes their bootstrap scores paired.
    """
    rng = np.random.default_rng(seed)

    return rng.integers(0, n, size = (n_resamples, n))


def bootstrap_macro_f1(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    indices: np.ndarray,
    labels: tuple[str, ...] = LABELS,
    ) -> np.ndarray:
    """
    Return the macro F1 of each bootstrap resample.

    Args:
        y_true: True labels.
        y_pred: Predicted labels, aligned with y_true.
        indices: Output of bootstrap_indices for len(y_true) rows.
        labels: Class names.
    Returns:
        One macro F1 per resample.
    """
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)

    return np.array([
        f1_score(true[rows], pred[rows], labels = list(labels), average = 'macro', zero_division = 0)
        for rows in indices
        ])


def interval(values: np.ndarray, *, level: float = 0.95) -> tuple[float, float]:
    """
    Return the central percentile interval of bootstrap values.
    """
    tail = (1 - level) / 2 * 100

    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def save_predictions(frame: pd.DataFrame, predictions: pd.Series, path: Path) -> None:
    """
    Write one prediction file with the columns every evaluation reads: row, label, prediction, and ticker if present.
    """
    path.parent.mkdir(parents = True, exist_ok = True)
    output = pd.DataFrame({'row': range(len(frame)), 'label': frame['label'], 'prediction': predictions})
    if 'ticker' in frame:
        output['ticker'] = frame['ticker']
    output.to_csv(path, index = False)
