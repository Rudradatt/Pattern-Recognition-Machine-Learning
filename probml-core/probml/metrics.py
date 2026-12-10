"""Classification and regression metrics."""
import numpy as np


def confusion_counts(y_true, y_pred, positive=1):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == positive) & (y_pred == positive)).sum())
    fp = int(((y_true != positive) & (y_pred == positive)).sum())
    fn = int(((y_true == positive) & (y_pred != positive)).sum())
    tn = int(((y_true != positive) & (y_pred != positive)).sum())
    return tp, fp, fn, tn


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def precision(y_true, y_pred, positive=1):
    tp, fp, _, _ = confusion_counts(y_true, y_pred, positive)
    return tp / (tp + fp) if tp + fp else 0.0


def recall(y_true, y_pred, positive=1):
    tp, _, fn, _ = confusion_counts(y_true, y_pred, positive)
    return tp / (tp + fn) if tp + fn else 0.0


def f1_score(y_true, y_pred, positive=1):
    p, r = precision(y_true, y_pred, positive), recall(y_true, y_pred, positive)
    return 2 * p * r / (p + r) if p + r else 0.0


def mse(y, yhat):
    return float(((np.asarray(y) - np.asarray(yhat)) ** 2).mean())


def rmse(y, yhat):
    return float(np.sqrt(mse(y, yhat)))


def mae(y, yhat):
    return float(np.abs(np.asarray(y) - np.asarray(yhat)).mean())


def r2_score(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())
