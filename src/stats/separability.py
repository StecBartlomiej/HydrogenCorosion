from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

_EPS = 1e-12


def fisher_ratio(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Per-band Fisher's discriminant ratio between two classes:
    (mean1-mean2)**2 / (var1+var2). x1, x2: (n_samples, n_bands)."""
    mean1, mean2 = x1.mean(axis=0), x2.mean(axis=0)
    var_sum = x1.var(axis=0) + x2.var(axis=0)
    var_sum = np.where(var_sum == 0, _EPS, var_sum)
    return (mean1 - mean2) ** 2 / var_sum


def anova_f_stat(*class_arrays: np.ndarray) -> np.ndarray:
    """Per-band ANOVA F-statistic across >=2 classes (between-class variance
    / within-class variance), via sklearn.feature_selection.f_classif."""
    X = np.vstack(class_arrays)
    y = np.concatenate([np.full(arr.shape[0], i) for i, arr in enumerate(class_arrays)])
    f_values, _ = f_classif(X, y)
    return f_values


def bhattacharyya_distance(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Per-band Bhattacharyya distance between two classes, assuming a
    univariate Gaussian per band."""
    mean1, mean2 = x1.mean(axis=0), x2.mean(axis=0)
    var1 = np.maximum(x1.var(axis=0), _EPS)
    var2 = np.maximum(x2.var(axis=0), _EPS)
    term1 = 0.25 * np.log(0.25 * (var1 / var2 + var2 / var1 + 2))
    term2 = 0.25 * (mean1 - mean2) ** 2 / (var1 + var2)
    return term1 + term2


def jm_distance(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Per-band Jeffries-Matusita distance, range [0, 2]."""
    return 2 * (1 - np.exp(-bhattacharyya_distance(x1, x2)))


def compute_separability_table(classes: dict[str, np.ndarray], wavelengths: np.ndarray) -> pd.DataFrame:
    """classes: class_name -> (n_samples, n_bands), same n_bands across all
    keys, matching len(wavelengths). Returns a tidy DataFrame with columns
    band, wavelength, metric, class_pair, score - Fisher + JM per pair of
    classes, plus ANOVA F-stat (class_pair="all") if there are >= 2 classes.
    Transform/dataset-agnostic; the caller tags those columns afterward."""
    names = list(classes.keys())
    bands = np.arange(len(wavelengths))
    blocks = []

    def block(metric, class_pair, scores):
        return pd.DataFrame({
            "band": bands,
            "wavelength": wavelengths,
            "metric": metric,
            "class_pair": class_pair,
            "score": scores,
        })

    for a, b in combinations(names, 2):
        pair = f"{a}_vs_{b}"
        blocks.append(block("fisher", pair, fisher_ratio(classes[a], classes[b])))
        blocks.append(block("jm", pair, jm_distance(classes[a], classes[b])))

    if len(names) >= 2:
        blocks.append(block("anova_f", "all", anova_f_stat(*(classes[n] for n in names))))

    return pd.concat(blocks, ignore_index=True)
