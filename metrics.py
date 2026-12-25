import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def expected_calibration_error(probs, labels, n_bins=15):
    """ECE: average gap between confidence and accuracy across confidence bins."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(probs, labels, n_bins=10):
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    return np.array(xs), np.array(ys)


def summarize(probs, labels):
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(1, keepdims=True)  # rows must sum to 1 exactly for AUC
    pred = probs.argmax(1)
    out = {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "ece": expected_calibration_error(probs, labels),
    }
    try:
        out["macro_auc"] = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError:  # a class missing from the split
        out["macro_auc"] = float("nan")
    return out


def selective_accuracy(probs, labels, uncertainty, keep_fracs=(1.0, 0.9, 0.8, 0.7, 0.5)):
    """Accuracy when the model abstains on its most uncertain cases."""
    order = np.argsort(uncertainty)  # most certain first
    correct = (probs.argmax(1) == labels).astype(float)[order]
    return {f: float(correct[: max(1, int(len(correct) * f))].mean()) for f in keep_fracs}
