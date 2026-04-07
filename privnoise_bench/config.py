"""
Feature group definitions for the Criteo dataset.

Group A: First-party data (never affected by privacy noise)
Group B: Contextual data (rarely affected)
Group C: Cross-site tracking data (affected by privacy mechanisms)
"""

# Criteo dataset: 13 numerical (I1-I13) + 26 categorical (C1-C26) = 39 features
GROUP_A_COLS = list(range(0, 8))    # First-party: I1-I8 (8 features)
GROUP_B_COLS = list(range(8, 13))   # Contextual: I9-I13 (5 features)
GROUP_C_COLS = list(range(13, 39))  # Cross-site tracking: C1-C26 (26 features)
