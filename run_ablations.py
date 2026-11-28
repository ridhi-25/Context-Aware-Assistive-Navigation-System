"""
run_ablations.py
================
Wrapper redirecting to the corrected and validated ablation runner: run_ablation_study.py.
Follows sequence-independent evaluation methodology, matching eval_alerts.py and
the frozen results_alerts_test_final.csv benchmark.
"""

from run_ablation_study import main

if __name__ == "__main__":
    main()
