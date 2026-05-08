"""Loss functions. Each returns (loss, dL/d(output)) for a batch."""

import numpy as np


def mse(pred, y):
    """Half mean squared error: L = 1/(2n) * sum ||pred_i - y_i||^2."""
    n = pred.shape[0]
    diff = pred - y.reshape(pred.shape)
    return 0.5 * np.sum(diff**2) / n, diff / n


def softmax_cross_entropy(logits, y):
    """Mean cross-entropy of softmax(logits) against integer labels y.

    The gradient with respect to the logits is (softmax(logits) - onehot(y)) / n.
    Logits are shifted by their row max before exponentiating, which leaves
    softmax unchanged but avoids overflow.
    """
    n = logits.shape[0]
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    rows = np.arange(n)
    loss = -log_p[rows, y].mean()
    grad = np.exp(log_p)
    grad[rows, y] -= 1.0
    return loss, grad / n


LOSSES = {"mse": mse, "cross_entropy": softmax_cross_entropy}
