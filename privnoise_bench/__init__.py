"""
PrivNoise-Bench: A Benchmark for Privacy-Induced Noise in Conversion Prediction.

Provides 8 privacy noise injectors, 8 composite profiles, and analysis tools
for evaluating learning-with-noisy-labels methods under realistic privacy
constraints (ATT, SKAN, DP, Aggregation, Cookie deprecation, etc.).

Quick start::

    import privnoise_bench as pnb

    # List available profiles
    for name, p in pnb.PROFILES.items():
        print(f"{name}: {p['description']}")

    # Apply a profile
    X_noisy, y_noisy, info = pnb.apply_noise_profile(
        X_train, y_train, t_train, profile_name="ios_user"
    )
"""

from .noise import (
    SEVERITY,
    NOISE_TAXONOMY,
    noise_att_optout,
    noise_dp_flip,
    noise_skan_delay,
    noise_aggregation,
    noise_cookie_expiry,
    noise_idfa_missing,
    noise_k_anonymity,
    noise_topics_api,
    apply_noise_profile,
)
from .profiles import PROFILES
from .config import GROUP_A_COLS, GROUP_B_COLS, GROUP_C_COLS
from .analysis import compute_noise_transition_matrix, summarize_noise_info

__version__ = "0.1.0"
