"""
Multi-Variable Risk & Impact Driver Scoring Pipeline
----------------------------------------------------
• Composite ESG / risk scores via sector-relative z-scores
• PCA factor extraction for latent risk structure
• Variance attribution across industry cohorts, geographies, operational profiles
• Key-driver identification (Random Forest permutation importance)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_PLOTS = Path(__file__).resolve().parents[1] / "outputs" / "plots"
OUT_REPORTS = Path(__file__).resolve().parents[1] / "outputs" / "reports"

# Higher value = higher risk (negative sign for beneficial metrics)
RISK_FEATURES = {
    "ghg_intensity_tco2e_per_musd": +1,
    "scope1_plus_2": +1,
    "energy_consumption_mwh": +1,
    "water_consumption_m3": +1,
    "safety_trir": +1,
    "female_workforce_pct": -1,       # higher diversity → lower social risk
    "board_independence_pct": -1,     # higher independence → lower gov risk
}


def load_panel(prefer_cleaned: bool = True) -> pd.DataFrame:
    cleaned = PROCESSED / "risk_panel_cleaned.csv"
    fallback = PROCESSED / "esg_panel_cleaned.csv"
    valued = PROCESSED / "esg_with_impact_valuation.csv"

    if prefer_cleaned and cleaned.exists():
        return pd.read_csv(cleaned)
    if valued.exists():
        return pd.read_csv(valued)
    if fallback.exists():
        return pd.read_csv(fallback)
    raise FileNotFoundError("No cleaned panel found. Run data_cleansing.py first.")


def compute_composite_scores(df: pd.DataFrame, year: int = 2023) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    data = df.query("reporting_year == @year").copy()
    features = list(RISK_FEATURES.keys())

    # Ensure required columns exist
    for f in features:
        if f not in data.columns:
            if f == "scope1_plus_2" and "scope1_tco2e" in data.columns:
                data["scope1_plus_2"] = data["scope1_tco2e"].fillna(0) + data["scope2_tco2e"].fillna(0)
            else:
                raise KeyError(f"Missing feature: {f}")

    # Sector-relative z-scores (more meaningful than global z-scores for ESG)
    z_cols = []
    for feat, direction in RISK_FEATURES.items():
        z = data.groupby("sector")[feat].transform(
            lambda x: (x - x.mean()) / (x.std(ddof=0) + 1e-9)
        )
        data[f"z_{feat}"] = z.fillna(0) * direction
        z_cols.append(f"z_{feat}")

    data["esg_risk_score_raw"] = data[z_cols].mean(axis=1)
    data["esg_risk_percentile"] = data["esg_risk_score_raw"].rank(pct=True) * 100
    data["risk_tier"] = pd.cut(
        data["esg_risk_percentile"],
        bins=[-np.inf, 25, 50, 75, np.inf],
        labels=["Low", "Moderate", "Elevated", "High"],
    )

    # PCA for latent risk factors
    X = data[features].fillna(data[features].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=3, random_state=42)
    comps = pca.fit_transform(X_scaled)
    data["pca_factor_1"] = comps[:, 0]
    data["pca_factor_2"] = comps[:, 1]
    data["pca_factor_3"] = comps[:, 2]

    loadings = pd.DataFrame(
        pca.components_.T,
        index=features,
        columns=["PC1", "PC2", "PC3"],
    )
    var_explained = pd.Series(pca.explained_variance_ratio_, index=["PC1", "PC2", "PC3"])

    return data, loadings, var_explained


def key_driver_analysis(df: pd.DataFrame, year: int = 2023) -> pd.DataFrame:
    """Identify high-signal drivers of GHG intensity / risk using RF + permutation importance."""
    data = df.query("reporting_year == @year").copy()
    feature_cols = [
        "revenue_musd",
        "employees",
        "energy_consumption_mwh",
        "water_consumption_m3",
        "female_workforce_pct",
        "board_independence_pct",
        "safety_trir",
    ]
    dummies = pd.get_dummies(data[["sector", "region"]], drop_first=True)
    X = pd.concat([data[feature_cols], dummies], axis=1).fillna(0)
    y = data["ghg_intensity_tco2e_per_musd"]

    model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X, y)
    perm = permutation_importance(model, X, y, n_repeats=12, random_state=42, n_jobs=-1)

    importance = (
        pd.DataFrame({"feature": X.columns, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    print(f"Driver model in-sample R²: {model.score(X, y):.3f}")
    return importance


def variance_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """Between-group variance share by sector and region."""
    overall_var = df["esg_risk_score_raw"].var()
    rows = []
    for dim in ["sector", "region"]:
        means = df.groupby(dim)["esg_risk_score_raw"].mean()
        sizes = df.groupby(dim).size()
        between = ((means - df["esg_risk_score_raw"].mean()) ** 2 * sizes).sum() / len(df)
        rows.append(
            {
                "dimension": dim,
                "between_group_var_share": round(between / overall_var, 4) if overall_var > 0 else 0,
                "n_groups": df[dim].nunique(),
            }
        )
    return pd.DataFrame(rows)


def plot_risk_distribution(df: pd.DataFrame) -> None:
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(df["esg_risk_percentile"], bins=18, ax=axes[0], color="#3182bd", edgecolor="white")
    axes[0].set_title("ESG Risk Score Distribution (Percentile)")
    axes[0].set_xlabel("Risk Percentile (0 = lowest risk)")
    axes[0].spines[["top", "right"]].set_visible(False)

    order = ["Low", "Moderate", "Elevated", "High"]
    counts = df["risk_tier"].value_counts().reindex(order)
    colors = ["#2ca25f", "#99d8c9", "#fc9272", "#de2d26"]
    counts.plot(kind="bar", ax=axes[1], color=colors, rot=0)
    axes[1].set_title("Companies by Risk Tier")
    axes[1].set_ylabel("Count")
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "risk_score_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {OUT_PLOTS / 'risk_score_distribution.png'}")


def plot_pca_loadings(loadings: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(loadings, annot=True, cmap="RdBu_r", center=0, ax=ax, fmt=".2f")
    ax.set_title("PCA Loadings – Latent Risk Factors")
    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "pca_risk_loadings.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {OUT_PLOTS / 'pca_risk_loadings.png'}")


def plot_driver_importance(importance: pd.DataFrame, top_n: int = 12) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    top = importance.head(top_n).iloc[::-1]
    ax.barh(top["feature"], top["importance"], color="#2c7fb8")
    ax.set_xlabel("Permutation Importance")
    ax.set_title("Key Drivers of GHG Intensity / Risk")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "driver_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {OUT_PLOTS / 'driver_importance.png'}")


def run_scoring(year: int = 2023) -> pd.DataFrame:
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)

    df = load_panel()
    scored, loadings, var_exp = compute_composite_scores(df, year=year)
    importance = key_driver_analysis(df, year=year)
    attr = variance_attribution(scored)

    print(f"\n=== Risk Scoring Summary ({year}) ===")
    print(scored["risk_tier"].value_counts().sort_index().to_string())
    print(f"\nPCA variance explained: {var_exp.round(3).to_dict()}")
    print("\nVariance attribution (between-group share):")
    print(attr.to_string(index=False))
    print("\nTop drivers:")
    print(importance.head(8).to_string(index=False))

    plot_risk_distribution(scored)
    plot_pca_loadings(loadings)
    plot_driver_importance(importance)

    # Persist results
    cols = [
        "company_id", "company_name", "ticker", "sector", "region", "country",
        "revenue_musd", "scope1_plus_2", "ghg_intensity_tco2e_per_musd",
        "esg_risk_score_raw", "esg_risk_percentile", "risk_tier",
        "pca_factor_1", "pca_factor_2",
    ]
    available = [c for c in cols if c in scored.columns]
    scored[available].to_csv(OUT_REPORTS / f"company_risk_scores_{year}.csv", index=False)
    loadings.to_csv(OUT_REPORTS / "pca_loadings.csv")
    attr.to_csv(OUT_REPORTS / "variance_attribution.csv", index=False)
    importance.to_csv(OUT_REPORTS / "key_drivers.csv", index=False)

    with pd.ExcelWriter(OUT_REPORTS / "risk_scoring_report.xlsx", engine="openpyxl") as writer:
        scored[available].sort_values("esg_risk_percentile", ascending=False).to_excel(
            writer, sheet_name="Company_Scores", index=False
        )
        loadings.to_excel(writer, sheet_name="PCA_Loadings")
        attr.to_excel(writer, sheet_name="Variance_Attribution", index=False)
        importance.to_excel(writer, sheet_name="Key_Drivers", index=False)
        scored.groupby(["sector", "risk_tier"]).size().unstack(fill_value=0).to_excel(
            writer, sheet_name="Sector_x_Tier"
        )

    print(f"\nAll artefacts written to {OUT_REPORTS} and {OUT_PLOTS}")
    return scored


if __name__ == "__main__":
    run_scoring()
