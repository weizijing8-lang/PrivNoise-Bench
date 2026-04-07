"""
Command-line interface for PrivNoise-Bench.

Usage:
    privnoise-bench list                     # List all profiles
    privnoise-bench describe ios_user        # Describe a profile
    privnoise-bench apply ios_user data.npz  # Apply noise to data
    privnoise-bench sweep att_optout data.npz  # Sweep severity levels
"""

import argparse
import sys
import numpy as np


def cmd_list(args):
    """List all available noise profiles."""
    from .profiles import PROFILES
    print(f"{'Profile':<16} {'Tier':<6} {'Description'}")
    print("-" * 72)
    for name, p in PROFILES.items():
        print(f"{name:<16} {p['tier']:<6} {p['description']}")


def cmd_describe(args):
    """Describe a specific profile or noise type."""
    from .profiles import PROFILES
    from .noise import NOISE_TAXONOMY

    target = args.name
    if target in PROFILES:
        p = PROFILES[target]
        print(f"Profile: {target}")
        print(f"  Tier:        {p['tier']}")
        print(f"  Category:    {p.get('category', 'N/A')}")
        print(f"  Description: {p['description']}")
        print(f"  Noise types:")
        for nt, sev in p["noise"].items():
            # Find in taxonomy
            for cat in NOISE_TAXONOMY.values():
                if nt in cat:
                    info = cat[nt]
                    print(f"    - {nt} @ {sev}: {info['description']} [{info['direction']}]")
                    break
    else:
        # Try as noise type
        found = False
        for cat_name, cat in NOISE_TAXONOMY.items():
            if target in cat:
                info = cat[target]
                print(f"Noise type: {target}")
                print(f"  Category:    {cat_name}")
                print(f"  Mechanism:   {info['mechanism']}")
                print(f"  Direction:   {info['direction']}")
                print(f"  Description: {info['description']}")
                found = True
                break
        if not found:
            print(f"Unknown profile or noise type: {target}")
            print(f"Available profiles: {list(PROFILES.keys())}")
            sys.exit(1)


def cmd_apply(args):
    """Apply a noise profile to a dataset."""
    from .noise import apply_noise_profile
    from .analysis import compute_noise_transition_matrix, summarize_noise_info

    data = np.load(args.data_path)
    X = data["X"] if "X" in data else data["X_train"]
    y = data["y"] if "y" in data else data["y_train"]
    t = data["t"] if "t" in data else np.sort(np.random.uniform(0, 30, len(y)))

    rng = np.random.RandomState(args.seed)
    X_n, y_n, noise_info = apply_noise_profile(X, y, t, profile_name=args.profile, rng=rng)

    print(summarize_noise_info(noise_info))

    # Compute transition matrix
    T, stats = compute_noise_transition_matrix(y, y_n)
    print(f"\nTransition matrix P(y_noisy | y_clean):")
    print(f"  P(0→0)={T[0,0]:.3f}  P(0→1)={T[0,1]:.3f}")
    print(f"  P(1→0)={T[1,0]:.3f}  P(1→1)={T[1,1]:.3f}")
    print(f"  Direction: {stats['dominant_direction']}")

    if args.output:
        np.savez(args.output, X=X_n, y=y_n, y_clean=y, **noise_info)
        print(f"\nSaved to {args.output}")


def cmd_sweep(args):
    """Sweep a noise type across all severity levels."""
    from .analysis import noise_rate_sweep

    data = np.load(args.data_path)
    X = data["X"] if "X" in data else data["X_train"]
    y = data["y"] if "y" in data else data["y_train"]
    t = data["t"] if "t" in data else np.sort(np.random.uniform(0, 30, len(y)))

    results = noise_rate_sweep(y, X, t, args.noise_type)
    print(f"{'Severity':<10} {'FN Rate':<10} {'FP Rate':<10} {'Noise Rate':<12} {'Direction'}")
    print("-" * 55)
    for r in results:
        if "false_negative_rate" in r:
            print(f"{r['severity']:<10} {r['false_negative_rate']:<10.3f} "
                  f"{r['false_positive_rate']:<10.3f} {r['noise_rate']:<12.3f} "
                  f"{r['dominant_direction']}")
        else:
            print(f"{r['severity']:<10} feature_info_loss={r.get('feature_info_loss', 0):.3f}")


def main():
    parser = argparse.ArgumentParser(
        prog="privnoise-bench",
        description="PrivNoise-Bench: Privacy noise benchmark for conversion prediction",
    )
    subparsers = parser.add_subparsers(dest="command")

    # list
    subparsers.add_parser("list", help="List all noise profiles")

    # describe
    p_desc = subparsers.add_parser("describe", help="Describe a profile or noise type")
    p_desc.add_argument("name", help="Profile name or noise type name")

    # apply
    p_apply = subparsers.add_parser("apply", help="Apply noise profile to data")
    p_apply.add_argument("profile", help="Profile name")
    p_apply.add_argument("data_path", help="Path to .npz data file")
    p_apply.add_argument("-o", "--output", help="Output .npz path")
    p_apply.add_argument("--seed", type=int, default=42, help="Random seed")

    # sweep
    p_sweep = subparsers.add_parser("sweep", help="Sweep noise type across severities")
    p_sweep.add_argument("noise_type", help="Noise type name")
    p_sweep.add_argument("data_path", help="Path to .npz data file")

    args = parser.parse_args()
    if args.command == "list":
        cmd_list(args)
    elif args.command == "describe":
        cmd_describe(args)
    elif args.command == "apply":
        cmd_apply(args)
    elif args.command == "sweep":
        cmd_sweep(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
