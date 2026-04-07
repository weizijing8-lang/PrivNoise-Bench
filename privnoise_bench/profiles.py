"""
Predefined composite noise profiles for PrivNoise-Bench.

Profiles are organized into 3 tiers:
  Tier 1 — Isolated: single noise category (label-only or feature-only)
  Tier 2 — Realistic: combinations observed in real platforms
  Tier 3 — Stress test: extreme combinations for robustness evaluation
"""

from .noise import NOISE_TAXONOMY

# Re-export taxonomy
__all__ = ["PROFILES", "NOISE_TAXONOMY"]

PROFILES = {
    # ── Tier 1: Isolated ──────────────────────────────────────
    "label_light": {
        "tier": 1,
        "category": "label_only",
        "description": "Light label noise: ATT 30% + SKAN 15% + DP easy",
        "noise": {"att_optout": "easy", "skan_delay": "easy", "dp_flip": "easy"},
    },
    "label_heavy": {
        "tier": 1,
        "category": "label_only",
        "description": "Heavy label noise: ATT 75% + SKAN 55% + DP hard",
        "noise": {"att_optout": "hard", "skan_delay": "hard", "dp_flip": "hard"},
    },
    "feature_light": {
        "tier": 1,
        "category": "feature_only",
        "description": "Light feature noise: Cookie easy + IDFA easy",
        "noise": {"cookie_expiry": "easy", "idfa_missing": "easy"},
    },
    "feature_heavy": {
        "tier": 1,
        "category": "feature_only",
        "description": "Heavy feature noise: Cookie hard + IDFA hard + Topics hard",
        "noise": {"cookie_expiry": "hard", "idfa_missing": "hard", "topics_api": "hard"},
    },

    # ── Tier 2: Realistic ─────────────────────────────────────
    "ios_user": {
        "tier": 2,
        "category": "realistic",
        "description": "iPhone user post-ATT: ATT 75% + SKAN hard + IDFA hard",
        "noise": {"att_optout": "hard", "skan_delay": "hard", "idfa_missing": "hard"},
    },
    "chrome_2025": {
        "tier": 2,
        "category": "realistic",
        "description": "Chrome 2025 post-cookie: Cookie hard + Topics hard + DP medium",
        "noise": {"cookie_expiry": "hard", "topics_api": "hard", "dp_flip": "medium"},
    },
    "gdpr_strict": {
        "tier": 2,
        "category": "realistic",
        "description": "GDPR strict compliance: k-anon hard + Aggregation medium + DP hard",
        "noise": {"k_anonymity": "hard", "aggregation": "medium", "dp_flip": "hard"},
    },

    # ── Tier 3: Stress test ───────────────────────────────────
    "worst_case": {
        "tier": 3,
        "category": "stress_test",
        "description": "All 8 noise types at hard severity",
        "noise": {
            "att_optout": "hard", "dp_flip": "hard", "skan_delay": "hard",
            "aggregation": "hard", "cookie_expiry": "hard", "idfa_missing": "hard",
            "k_anonymity": "hard", "topics_api": "hard",
        },
    },
}
