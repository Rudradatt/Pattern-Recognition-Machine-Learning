"""Central Limit Theorem demo: (Z_N - N mu) / (sigma sqrt N) -> N(0,1)."""
import numpy as np


def standardized_sums(sampler, mu, sigma, N, trials=20000, seed=0):
    """sampler(rng, size) returns an array of that shape. Returns standardised sums."""
    rng = np.random.default_rng(seed)
    Z = sampler(rng, (trials, N)).sum(axis=1)
    return (Z - N * mu) / (sigma * np.sqrt(N))


def excess_kurtosis(z):
    z = np.asarray(z)
    return float(((z - z.mean()) ** 4).mean() / z.var() ** 2 - 3)
