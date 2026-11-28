"""Load cleaned risk panel and scores into SQLite for SQL-driven analysis."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "risk_scoring.db"


def main() -> None:
    processed = ROOT / "data" / "processed"
    panel_path = processed / "risk_panel_cleaned.csv"
    if not panel_path.exists():
        panel_path = processed / "esg_panel_cleaned.csv"
    panel = pd.read_csv(panel_path)

    scores_path = ROOT / "outputs" / "reports" / "company_risk_scores_2023.csv"
    scores = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame()

    master = (
        panel[["company_id", "company_name", "ticker", "sector", "country", "region"]]
        .drop_duplicates("company_id")
    )

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))

    master.to_sql("company_master", conn, if_exists="replace", index=False)
    panel.to_sql("risk_panel", conn, if_exists="replace", index=False)
    if not scores.empty:
        scores.to_sql("risk_scores", conn, if_exists="replace", index=False)

    conn.execute("CREATE INDEX IF NOT EXISTS idx_panel_year ON risk_panel(reporting_year)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_master_sector ON company_master(sector)")
    conn.commit()

    print(f"SQLite DB ready → {DB_PATH}")
    print("Tables:", [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()])

    # Smoke-test query
    if not scores.empty:
        q = """
        SELECT sector, risk_tier, COUNT(*) AS n
        FROM risk_scores
        GROUP BY sector, risk_tier
        ORDER BY sector, risk_tier
        LIMIT 12
        """
        print("\nSample – sector × risk tier counts:")
        print(pd.read_sql(q, conn).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
