"""Fit a fixed linear map from one gait period of sensors to mean body velocity (x,y)."""

import json
from pathlib import Path

import numpy as np


def fit(x, y, penalty):
    # Keep all 34 channels and use a common scale per observation family.
    n = x.shape[0]
    reshape = x.reshape(n, -1)
    center = reshape.mean(axis=0)
    mean = y.mean(axis=0)
    var = np.tile(
        np.array([0.003] * 3 + [0.002] * 3 + [0.002] * 12 + [0.006] * 12 + [0.014] * 4), 14
    )
    X = (reshape - center) / var
    weights = (
        np.linalg.solve(X.T @ X + n * penalty * np.eye(X.shape[1]), X.T @ (y - mean)) / var[:, None]
    )
    return mean - center @ weights, weights


def evaluate(x, y, coeff, show=False):
    bias, w = coeff
    pred = x.reshape(*x.shape[:2], -1) @ w + bias
    residual = pred - y
    series = residual.mean(axis=1)
    if show:
        r = np.sqrt(np.mean(residual**2, axis=(0, 1)))
        print(
            "RMS mm/s",
            np.round(1000 * r, 3).tolist(),
            "mean",
            np.round(1000 * np.mean(abs(series), axis=0), 3).tolist(),
            "p95",
            np.round(1000 * np.percentile(abs(series), 95, axis=0), 3).tolist(),
            "worst",
            np.round(1000 * np.max(abs(series), axis=0), 3).tolist(),
            flush=True,
        )
    return series


if __name__ == "__main__":
    data = np.load("stride_samples.npz")
    x = data["obs"].astype(float)
    y = data["v"]
    print(x.shape, y.shape)
    cut = 4 * len(x) // 5
    for p in [0.001, 0.01, 0.05, 0.2, 1.0, 4.0, 20.0, 100.0]:
        print(p, end=" ")
        coeff = fit(x[:cut].reshape(-1, 14, 34), y[:cut].reshape(-1, 2), p)
        evaluate(x[cut:], y[cut:], coeff, True)
    beta = 0.2
    bias, w = fit(x[:cut].reshape(-1, 14, 34), y[:cut].reshape(-1, 2), beta)
    Path("observer.json").write_text(
        json.dumps(
            dict(
                bias=bias.tolist(),
                weights=w.reshape(14, 34, 2).tolist(),
                penalty=beta,
                train=cut,
                test=len(x) - cut,
            ),
            separators=(",", ":"),
        )
        + "\n"
    )
