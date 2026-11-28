"""
End-to-end runner for the Multi-Variable Risk & Impact Driver Scoring Pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_cleansing import run_cleansing
from risk_scoring import run_scoring
from load_to_sql import main as load_sql


def main() -> None:
    print("=" * 62)
    print("Multi-Variable Risk & Impact Driver Scoring Pipeline")
    print("=" * 62)

    print("\n[1/3] High-dimensional data cleansing & imputation...")
    run_cleansing()

    print("\n[2/3] Composite risk scoring, PCA factors & key-driver analysis...")
    run_scoring(year=2023)

    print("\n[3/3] Loading tables into SQLite...")
    load_sql()

    print("\n" + "=" * 62)
    print("Pipeline complete.")
    print("  data/processed/     → cleaned panel + SQLite DB")
    print("  outputs/plots/      → risk distribution, PCA loadings, drivers")
    print("  outputs/reports/    → company scores, Excel report, CSVs")
    print("=" * 62)


if __name__ == "__main__":
    main()
