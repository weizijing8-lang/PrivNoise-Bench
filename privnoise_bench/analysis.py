"""
Noise analysis utilities for PrivNoise-Bench.

Provides tools for characterizing and visualizing the noise structure
introduced by privacy mechanisms.
"""

import numpy as np


def compute_noise_transition_matrix(y_clean, y_noisy, threshold=0.5):
    """Compute the 2x2 noise transition matrix P(y_noisy | y_clean).

    For binary classification:
        T[i, j] = P(y_noisy = j | y_clean = i)

    Parameters
    ----------
    y_clean : np.ndarray  Ground-truth binary labels.
    y_noisy : np.ndarray  Noisy labels (binary or soft).
    threshold : float  Threshold for binarizing soft labels.

    Returns
    -------
    T : np.ndarray  Shape (2, 2) transition matrix.
    stats : dict  Additional statistics.
    """
    y_c = (np.asarray(y_clean) > threshold).astype(int)
    y_n = (np.asarray(y_noisy) > threshold).astype(int)

    T = np.zeros((2, 2), dtype=np.float64)
    for true_label in [0, 1]:
        mask = y_c == true_label
        n_total = mask.sum()
        if n_total == 0:
            continue
        for noisy_label in [0, 1]:
            T[true_label, noisy_label] = (y_n[mask] == noisy_label).sum() / n_total

    # Derived statistics
    fn_rate = T[1, 0]  # P(noisy=0 | clean=1) — false negative
    fp_rate = T[0, 1]  # P(noisy=1 | clean=0) — false positive
    clean_rate = (y_c == y_n).mean()

    stats = {
        "transition_matrix": T,
        "false_negative_rate": float(fn_rate),
        "false_positive_rate": float(fp_rate),
        "clean_rate": float(clean_rate),
        "noise_rate": float(1 - clean_rate),
        "is_asymmetric": abs(fn_rate - fp_rate) > 0.05,
        "dominant_direction": "false_negative" if fn_rate > fp_rate + 0.05
                              else "false_positive" if fp_rate > fn_rate + 0.05
                              else "symmetric",
    }
    return T, stats


def summarize_noise_info(noise_info):
    """Pretty-print a noise_info dict returned by apply_noise_profile.

    Parameters
    ----------
    noise_info : dict  As returned by apply_noise_profile().

    Returns
    -------
    summary : str  Human-readable summary.
    """
    lines = []
    tag = noise_info.get("profile_name", "custom")
    lines.append(f"Profile: {tag}")
    lines.append(f"  Composite FN rate:  {noise_info['fn_rate']:.3f}")
    lines.append(f"  Composite Sym rate: {noise_info['sym_rate']:.3f}")
    lines.append(f"  Observed pos rate:  {noise_info['observed_pos_rate']:.3f}")
    lines.append(f"  Estimated true pos: {noise_info['estimated_true_pos_rate']:.3f}")
    lines.append(f"  Class prior (π):    {noise_info['class_prior']:.3f}")

    if "applied" in noise_info:
        lines.append(f"  Applied noise steps:")
        for step in noise_info["applied"]:
            nt = step.get("noise_type", "?")
            sev = step.get("severity", "?")
            rate = step.get("rate", "")
            rate_str = f" (rate={rate:.3f})" if isinstance(rate, float) else ""
            lines.append(f"    - {nt} @ {sev}{rate_str}")

    return "\n".join(lines)


def noise_rate_sweep(y_clean, X_train, t_train, noise_type, rng=None,
                     severities=None):
    """Sweep a single noise type across all severities and return statistics.

    Parameters
    ----------
    y_clean : np.ndarray  Ground-truth labels.
    X_train : np.ndarray  Feature matrix (needed for aggregation noise).
    t_train : np.ndarray  Timestamps (needed for SKAN delay).
    noise_type : str  One of the 8 noise type names.
    rng : np.random.RandomState, optional
    severities : list of str, optional  Defaults to all 4 severities.

    Returns
    -------
    results : list of dict  One entry per severity with transition matrix stats.
    """
    from .noise import (
        SEVERITY, noise_att_optout, noise_dp_flip, noise_skan_delay,
        noise_aggregation, noise_cookie_expiry, noise_idfa_missing,
        noise_k_anonymity, noise_topics_api,
    )

    if severities is None:
        severities = ["easy", "medium", "hard", "extreme"]

    label_injectors = {
        "att_optout": noise_att_optout,
        "dp_flip": noise_dp_flip,
        "skan_delay": noise_skan_delay,
        "aggregation": noise_aggregation,
    }
    feature_injectors = {
        "cookie_expiry": noise_cookie_expiry,
        "idfa_missing": noise_idfa_missing,
        "k_anonymity": noise_k_anonymity,
        "topics_api": noise_topics_api,
    }

    results = []
    for sev in severities:
        rng_copy = np.random.RandomState(42) if rng is None else rng

        if noise_type in label_injectors:
            fn = label_injectors[noise_type]
            if noise_type == "skan_delay":
                y_n, info = fn(y_clean.copy(), t_train, sev, rng_copy)
            elif noise_type == "aggregation":
                y_n, info = fn(y_clean.copy(), X_train, sev, rng_copy)
            else:
                y_n, info = fn(y_clean.copy(), sev, rng_copy)

            T, stats = compute_noise_transition_matrix(y_clean, y_n)
            results.append({"severity": sev, **info, **stats})

        elif noise_type in feature_injectors:
            fn = feature_injectors[noise_type]
            X_n = fn(X_train.copy(), sev, rng_copy)
            # For feature noise, measure information loss
            info_loss = 1.0 - np.corrcoef(
                X_train[:, 13:].flatten()[:10000],
                X_n[:, 13:].flatten()[:10000]
            )[0, 1]
            results.append({
                "severity": sev,
                "feature_info_loss": float(info_loss) if not np.isnan(info_loss) else 0.0,
            })

    return results
