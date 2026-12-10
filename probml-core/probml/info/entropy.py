"""Information theory (class lecture): information, entropy, cross-entropy, KL."""
import numpy as np


def information(p, base=2):
    """I = log(1/p)."""
    return float(-np.log(p) / np.log(base))


def entropy(p, base=2):
    """H(P) = -sum P log P  (0 log 0 := 0)."""
    p = np.asarray(p, dtype=float)
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum() / np.log(base))


def cross_entropy(p, q, base=2, eps=1e-12):
    """H(P,Q) = -sum P log Q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(-(p * np.log(np.clip(q, eps, 1))).sum() / np.log(base))


def kl_divergence(p, q, base=2):
    """D(P||Q) = H(P,Q) - H(P) = sum P log(P/Q) >= 0."""
    return cross_entropy(p, q, base) - entropy(p, base)
