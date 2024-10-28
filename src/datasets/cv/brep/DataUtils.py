import numpy as np


def load_labels(label_pathname):
    labels = np.loadtxt(label_pathname, dtype=np.int64)
    if labels.ndim == 0:
        labels = np.expand_dims(labels, 0)
    return labels
