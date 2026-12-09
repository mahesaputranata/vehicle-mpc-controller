def print_analysis_summary(meta):
    a = meta["analysis"]
    print("\n=== MPC ANALYSIS SUMMARY ===")
    for k, v in a.items():
        print(f"{k}: {v:.6f}")