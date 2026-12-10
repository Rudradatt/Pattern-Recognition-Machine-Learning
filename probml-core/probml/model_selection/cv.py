"""k-fold cross validation, stratified k-fold and time-series (forward chaining)."""
import numpy as np


def kfold_indices(n, k=5, shuffle=True, seed=0):
    idx = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    folds = np.array_split(idx, k)
    for i in range(k):
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, folds[i]


def stratified_kfold_indices(y, k=5, seed=0):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(k)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        rng.shuffle(ids)
        for i, part in enumerate(np.array_split(ids, k)):
            buckets[i].extend(part.tolist())
    for i in range(k):
        val = np.array(sorted(buckets[i]))
        train = np.array(sorted(j for t in range(k) if t != i for j in buckets[t]))
        yield train, val


def time_series_split(n, n_splits=4, gap=0):
    """Forward chaining: train on the past, validate on the next block (no shuffle)."""
    block = n // (n_splits + 1)
    for i in range(1, n_splits + 1):
        train_end = block * i
        val_start = train_end + gap
        val_end = min(val_start + block, n)
        if val_start >= n:
            break
        yield np.arange(0, train_end), np.arange(val_start, val_end)


def cross_val_score(make_model, X, y, scorer, splits):
    """make_model() returns a fresh model with fit/predict. Returns the fold scores.

    Put any scaler/imputer inside make_model's pipeline so it is fitted per fold.
    """
    X, y = np.asarray(X), np.asarray(y)
    scores = []
    for tr, va in splits:
        model = make_model().fit(X[tr], y[tr])
        scores.append(scorer(y[va], model.predict(X[va])))
    return scores
