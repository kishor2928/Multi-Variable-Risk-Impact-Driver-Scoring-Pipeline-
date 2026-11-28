"""
High-Dimensional Data Cleansing & Imputation
--------------------------------------------
Automated preprocessing and validation for large multi-variable corporate
ESG / risk datasets. Handles missing disclosures (often >30–50% sparsity)
through statistically sound, sector-aware imputation and normalisation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "corporate_esg_panel_2021_2023.csv"
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    df["reporting_year"] = df["reporting_year"].astype(int)
    return df


def profile_sparsity(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.isna()
        .mean()
        .mul(100)
        .round(1)
        .sort_values(ascending=False)
        .rename("pct_missing")
        .reset_index()
        .rename(columns={"index": "feature"})
    )


def sector_aware_impute(df: pd.DataFrame, numeric_cols: list[str]) -> Tuple[pd.DataFrame, dict]:
    """
    KNN imputation within sector (preserves industry structure).
    Falls back to sector median when too few complete observations.
    """
    out = df.copy()
    log = {}

    for sector, idx in out.groupby("sector").groups.items():
        block = out.loc[idx, numeric_cols]
        missing_before = block.isna().sum().to_dict()

        n_complete = block.dropna().shape[0]
        if n_complete >= 5 and n_complete / len(block) > 0.20:
            imputer = KNNImputer(n_neighbors=min(5, n_complete - 1))
            out.loc[idx, numeric_cols] = imputer.fit_transform(block)
        else:
            medians = block.median()
            out.loc[idx, numeric_cols] = block.fillna(medians)

        log[sector] = {
            "n_rows": len(idx),
            "missing_before": missing_before,
            "missing_after": out.loc[idx, numeric_cols].isna().sum().to_dict(),
        }

    # Global safety net
    for col in numeric_cols:
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())

    return out, log


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["scope1_plus_2"] = out["scope1_tco2e"].fillna(0) + out["scope2_tco2e"].fillna(0)
    out["log_scope1"] = np.log1p(out["scope1_tco2e"])
    out["log_intensity"] = np.log1p(out["ghg_intensity_tco2e_per_musd"])
    out["log_revenue"] = np.log1p(out["revenue_musd"])
    return out


def run_cleansing(year: int | None = None) -> pd.DataFrame:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    print("=== Sparsity Profile (raw) ===")
    print(profile_sparsity(raw).head(10).to_string(index=False))

    numeric_cols = [
        "scope1_tco2e",
        "scope2_tco2e",
        "scope3_tco2e",
        "ghg_intensity_tco2e_per_musd",
        "energy_consumption_mwh",
        "water_consumption_m3",
        "female_workforce_pct",
        "safety_trir",
        "employees",
        "board_independence_pct",
        "revenue_musd",
    ]

    cleaned, log = sector_aware_impute(raw, numeric_cols)
    cleaned = add_derived_features(cleaned)

    if year is not None:
        cleaned = cleaned.query("reporting_year == @year").copy()

    out_path = PROCESSED / "risk_panel_cleaned.csv"
    cleaned.to_csv(out_path, index=False)
    print(f"\nCleaned panel written → {out_path}  ({cleaned.shape[0]} rows)")
    return cleaned


if __name__ == "__main__":
    run_cleansing()
