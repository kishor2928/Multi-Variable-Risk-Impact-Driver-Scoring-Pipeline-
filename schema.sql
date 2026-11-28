-- ESG Impact Analytics Engine – SQLite schema (demo)
-- Mirrors the cleaned panel + valuation outputs for SQL-driven analysis

CREATE TABLE IF NOT EXISTS company_master (
    company_id      TEXT PRIMARY KEY,
    company_name    TEXT NOT NULL,
    ticker          TEXT,
    sector          TEXT,
    industry        TEXT,
    country         TEXT,
    region          TEXT
);

CREATE TABLE IF NOT EXISTS esg_disclosures (
    disclosure_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id      TEXT NOT NULL,
    reporting_year  INTEGER NOT NULL,
    revenue_musd    REAL,
    scope1_tco2e    REAL,
    scope2_tco2e    REAL,
    scope3_tco2e    REAL,
    ghg_intensity_tco2e_per_musd REAL,
    energy_consumption_mwh REAL,
    water_consumption_m3 REAL,
    employees       INTEGER,
    female_workforce_pct REAL,
    board_independence_pct REAL,
    safety_trir     REAL,
    has_net_zero_target INTEGER,
    third_party_verified INTEGER,
    FOREIGN KEY (company_id) REFERENCES company_master(company_id)
);

CREATE TABLE IF NOT EXISTS impact_valuations (
    company_id      TEXT,
    reporting_year  INTEGER,
    scope1_plus_2   REAL,
    carbon_damage_usd REAL,
    carbon_damage_pct_revenue REAL,
    esg_risk_percentile REAL,
    risk_tier       TEXT,
    PRIMARY KEY (company_id, reporting_year)
);

CREATE INDEX IF NOT EXISTS idx_esg_year ON esg_disclosures(reporting_year);
CREATE INDEX IF NOT EXISTS idx_esg_sector ON company_master(sector);
