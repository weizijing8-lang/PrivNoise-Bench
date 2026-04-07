"""
PrivNoise-Bench: Privacy noise injectors for conversion prediction.

8 noise types organized into 2 categories:
  Label noise (4): ATT Opt-out, DP Flip, SKAN Delay, Aggregation
  Feature noise (4): Cookie Expiry, IDFA Missing, k-Anonymity, Topics API

Each injector follows the signature:
  label_noise(y, severity, rng) -> (y_noisy, info_dict)
  feature_noise(X, severity, rng) -> X_noisy
"""

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .config import GROUP_A_COLS, GROUP_B_COLS, GROUP_C_COLS

# Severity mapping: human-readable -> index
SEVERITY = {"easy": 0, "medium": 1, "hard": 2, "extreme": 3}

# ── Noise taxonomy ──────────────────────────────────────────────
NOISE_TAXONOMY = {
    "label_noise": {
        "att_optout":  {"mechanism": "Apple ATT opt-out",       "direction": "false_negative",
                        "description": "Hides conversions from opted-out users"},
        "dp_flip":     {"mechanism": "Differential privacy",    "direction": "symmetric",
                        "description": "Randomly flips labels via randomized response"},
        "skan_delay":  {"mechanism": "SKAdNetwork postback",    "direction": "false_negative",
                        "description": "Loses late conversions outside observation window"},
        "aggregation": {"mechanism": "Aggregated reporting",    "direction": "soft_label",
                        "description": "Replaces individual labels with group averages"},
    },
    "feature_noise": {
        "cookie_expiry": {"mechanism": "Third-party cookie loss", "direction": "zeroing",
                          "description": "Zeros out cross-site tracking features"},
        "idfa_missing":  {"mechanism": "IDFA/GAID deprecation",   "direction": "coarsening",
                          "description": "Coarsens device-level features into buckets"},
        "k_anonymity":   {"mechanism": "k-Anonymity enforcement", "direction": "generalization",
                          "description": "Replaces rare feature values with median"},
        "topics_api":    {"mechanism": "Topics API bucketing",    "direction": "coarsening",
                          "description": "Buckets interest features into coarse topics"},
    },
}


# ================================================================
#  LABEL NOISE INJECTORS
# ================================================================

def noise_att_optout(y, severity="medium", rng=None):
    """ATT Opt-out: hide a fraction of positive labels (false negatives).

    Simulates Apple's App Tracking Transparency where opted-out users'
    conversions are not reported back to advertisers.

    Parameters
    ----------
    y : np.ndarray  Binary labels (0/1).
    severity : str  One of 'easy', 'medium', 'hard', 'extreme'.
    rng : np.random.RandomState, optional

    Returns
    -------
    y_noisy : np.ndarray
    info : dict  Keys: 'type', 'rate'.
    """
    optout_rates = [0.30, 0.50, 0.75, 0.90]
    rate = optout_rates[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    pos_idx = np.where(y == 1)[0]
    n_hide = int(len(pos_idx) * rate)
    hide_idx = rng.choice(pos_idx, n_hide, replace=False)
    y_n[hide_idx] = 0
    return y_n, {"type": "false_negative", "rate": rate, "n_affected": n_hide}


def noise_dp_flip(y, severity="medium", rng=None):
    """DP Flip: symmetric label flipping via randomized response.

    Simulates differential privacy mechanisms that add noise to
    aggregate conversion counts by flipping individual labels.

    Parameters
    ----------
    y : np.ndarray  Binary labels (0/1).
    severity : str  One of 'easy', 'medium', 'hard', 'extreme'.
    rng : np.random.RandomState, optional

    Returns
    -------
    y_noisy : np.ndarray
    info : dict  Keys: 'type', 'rate', 'epsilon'.
    """
    epsilons = [6.0, 4.0, 2.0, 1.0]
    eps = epsilons[SEVERITY[severity]]
    p_flip = 1.0 / (1.0 + np.exp(eps / 2.0))
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    flip_mask = rng.random(len(y)) < p_flip
    y_n[flip_mask] = 1 - y_n[flip_mask]
    n_flipped = int(flip_mask.sum())
    return y_n, {"type": "symmetric", "rate": p_flip, "epsilon": eps, "n_affected": n_flipped}


def noise_skan_delay(y, t, severity="medium", rng=None):
    """SKAN Delay: lose late conversions outside the observation window.

    Simulates SKAdNetwork's postback delay where conversions that
    occur after the observation window are not attributed.

    Parameters
    ----------
    y : np.ndarray  Binary labels (0/1).
    t : np.ndarray  Timestamps (used for context; actual delay is simulated).
    severity : str  One of 'easy', 'medium', 'hard', 'extreme'.
    rng : np.random.RandomState, optional

    Returns
    -------
    y_noisy : np.ndarray
    info : dict  Keys: 'type', 'rate'.
    """
    loss_rates = [0.15, 0.35, 0.55, 0.70]
    target_loss = loss_rates[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    y_n = y.copy()
    pos_idx = np.where(y == 1)[0]
    conv_delay = rng.exponential(scale=5.0, size=len(pos_idx))
    obs_window = np.percentile(conv_delay, (1 - target_loss) * 100)
    delayed_mask = conv_delay > obs_window
    delayed_idx = pos_idx[delayed_mask]
    y_n[delayed_idx] = 0
    actual_loss = len(delayed_idx) / max(len(pos_idx), 1)
    return y_n, {"type": "false_negative", "rate": actual_loss, "n_affected": len(delayed_idx)}


def noise_aggregation(y, X, severity="medium", rng=None):
    """Aggregation: replace individual labels with group averages.

    Simulates aggregated reporting APIs (e.g., Google Aggregation
    Service) where individual-level conversions are replaced by
    group-level conversion rates.

    Parameters
    ----------
    y : np.ndarray  Binary labels (0/1).
    X : np.ndarray  Feature matrix (used for clustering).
    severity : str  One of 'easy', 'medium', 'hard', 'extreme'.
    rng : np.random.RandomState, optional

    Returns
    -------
    y_noisy : np.ndarray  Soft labels (float32, 0.0–1.0).
    info : dict  Keys: 'type', 'rate'.
    """
    group_sizes = [50, 200, 1000, 5000]
    gs = group_sizes[SEVERITY[severity]]
    n = len(y)
    n_groups = max(n // gs, 1)
    rng = rng or np.random.RandomState(42)
    y_n = y.copy().astype(np.float32)
    km = MiniBatchKMeans(n_clusters=n_groups, random_state=42, batch_size=10000)
    group_ids = km.fit_predict(X[:, GROUP_A_COLS + GROUP_B_COLS])
    for g in range(n_groups):
        mask = group_ids == g
        if mask.sum() > 0:
            y_n[mask] = y[mask].mean()
    fn_rate = float(((y == 1) & (y_n < 0.5)).sum() / max((y == 1).sum(), 1))
    return y_n, {"type": "soft_label", "rate": fn_rate, "n_groups": n_groups}


# ================================================================
#  FEATURE NOISE INJECTORS
# ================================================================

def noise_cookie_expiry(X, severity="medium", rng=None):
    """Cookie Expiry: zero out cross-site tracking features for some users.

    Simulates third-party cookie deprecation where a fraction of users
    lose their cross-site tracking identifiers.
    """
    params = [(0.20, 0.30), (0.40, 0.50), (0.60, 0.70), (0.80, 0.90)]
    user_frac, feat_frac = params[SEVERITY[severity]]
    rng = rng or np.random.RandomState(42)
    X_n = X.copy()
    n = len(X)
    n_affected = int(n * user_frac)
    affected_idx = rng.choice(n, n_affected, replace=False)
    n_feat_zero = int(len(GROUP_C_COLS) * feat_frac)
    for idx in affected_idx:
        cols_to_zero = rng.choice(GROUP_C_COLS, n_feat_zero, replace=False)
        X_n[idx, cols_to_zero] = 0.0
    return X_n


def noise_idfa_missing(X, severity="medium", rng=None):
    """IDFA Missing: coarsen device-level features into buckets.

    Simulates IDFA/GAID deprecation where fine-grained device
    identifiers are replaced with coarse cohort IDs.
    """
    buckets = [1000, 100, 10, 1]
    n_buckets = buckets[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        X_n[:, col] = np.round(X_n[:, col] * n_buckets) / n_buckets
    return X_n


def noise_k_anonymity(X, severity="medium", rng=None):
    """k-Anonymity: replace rare feature values with median.

    Simulates k-anonymity enforcement where feature values appearing
    fewer than k times are generalized to the column median.
    """
    k_values = [5, 20, 100, 500]
    k = k_values[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        vals, counts = np.unique(X_n[:, col], return_counts=True)
        rare_vals = vals[counts < k]
        if len(rare_vals) > 0:
            col_median = np.median(X_n[:, col])
            for v in rare_vals:
                X_n[X_n[:, col] == v, col] = col_median
    return X_n


def noise_topics_api(X, severity="medium", rng=None):
    """Topics API: bucket interest features into coarse topics.

    Simulates Google's Topics API where fine-grained interest
    signals are replaced with a small set of topic categories.
    """
    n_topics = [500, 100, 50, 10]
    nt = n_topics[SEVERITY[severity]]
    X_n = X.copy()
    for col in GROUP_C_COLS:
        X_n[:, col] = np.round(X_n[:, col] * nt) / nt
    return X_n


# ================================================================
#  COMPOSITE NOISE APPLICATION
# ================================================================

def apply_noise_profile(X_train, y_train, t_train, profile_name=None,
                        severity_overrides=None, rng=None, verbose=True):
    """Apply a composite noise profile to training data.

    Parameters
    ----------
    X_train : np.ndarray  Feature matrix (n_samples, n_features).
    y_train : np.ndarray  Binary labels (n_samples,).
    t_train : np.ndarray  Timestamps (n_samples,).
    profile_name : str, optional  Name of a predefined profile from PROFILES.
    severity_overrides : dict, optional  Manual {noise_type: severity} mapping.
        If profile_name is given, this is ignored.
    rng : np.random.RandomState, optional
    verbose : bool  Whether to print noise application details.

    Returns
    -------
    X_noisy : np.ndarray
    y_noisy : np.ndarray
    noise_info : dict  Noise metadata including fn_rate, sym_rate, class_prior.
    """
    from .profiles import PROFILES as _PROFILES

    X_n = X_train.copy()
    y_n = y_train.copy().astype(np.float32)
    rng = rng or np.random.RandomState(42)

    if profile_name is not None:
        if profile_name not in _PROFILES:
            raise ValueError(f"Unknown profile '{profile_name}'. "
                             f"Available: {list(_PROFILES.keys())}")
        severity_overrides = _PROFILES[profile_name]["noise"]

    if severity_overrides is None:
        severity_overrides = {}

    fn_rates = []
    sym_rates = []
    noise_types = []
    applied = []

    for noise_type, sev in severity_overrides.items():
        if noise_type == "att_optout":
            y_n, info = noise_att_optout(y_n, sev, rng)
            fn_rates.append(info["rate"])
            noise_types.append(info["type"])
        elif noise_type == "dp_flip":
            y_n, info = noise_dp_flip(y_n, sev, rng)
            sym_rates.append(info["rate"])
            noise_types.append(info["type"])
        elif noise_type == "skan_delay":
            y_n, info = noise_skan_delay(y_n, t_train, sev, rng)
            fn_rates.append(info["rate"])
            noise_types.append(info["type"])
        elif noise_type == "aggregation":
            y_n, info = noise_aggregation(y_n, X_n, sev, rng)
            fn_rates.append(info["rate"])
            noise_types.append(info["type"])
        elif noise_type == "cookie_expiry":
            X_n = noise_cookie_expiry(X_n, sev, rng)
            info = {}
        elif noise_type == "idfa_missing":
            X_n = noise_idfa_missing(X_n, sev, rng)
            info = {}
        elif noise_type == "k_anonymity":
            X_n = noise_k_anonymity(X_n, sev, rng)
            info = {}
        elif noise_type == "topics_api":
            X_n = noise_topics_api(X_n, sev, rng)
            info = {}
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")

        applied.append({"noise_type": noise_type, "severity": sev, **info})

    # ── Compute composite noise statistics ──
    if fn_rates:
        composite_fn_rate = 1.0 - np.prod([1.0 - r for r in fn_rates])
    else:
        composite_fn_rate = 0.0

    composite_sym_rate = max(sym_rates) if sym_rates else 0.0

    observed_pos_rate = float(y_n.mean())
    if composite_fn_rate < 1.0:
        estimated_true_pos_rate = observed_pos_rate / (1.0 - composite_fn_rate)
    else:
        estimated_true_pos_rate = observed_pos_rate
    estimated_true_pos_rate = min(estimated_true_pos_rate, 0.5)

    noise_info = {
        "fn_rate": composite_fn_rate,
        "sym_rate": composite_sym_rate,
        "fn_rates": fn_rates,
        "sym_rates": sym_rates,
        "noise_types": noise_types,
        "observed_pos_rate": observed_pos_rate,
        "estimated_true_pos_rate": estimated_true_pos_rate,
        "class_prior": estimated_true_pos_rate,
        "applied": applied,
        "profile_name": profile_name,
    }

    if verbose:
        tag = profile_name or "custom"
        print(f"  [{tag}] FN={composite_fn_rate:.2f}, Sym={composite_sym_rate:.3f}, "
              f"obs_pos={observed_pos_rate:.3f}, est_true_pos={estimated_true_pos_rate:.3f}")

    return X_n, y_n, noise_info
