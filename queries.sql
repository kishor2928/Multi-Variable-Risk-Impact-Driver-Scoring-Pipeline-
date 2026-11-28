-- Analytical queries for the Multi-Variable Risk & Impact Driver Scoring Pipeline

-- 1. Risk tier distribution by sector
SELECT
    sector,
    risk_tier,
    COUNT(*) AS n_companies,
    ROUND(AVG(esg_risk_percentile), 1) AS avg_percentile
FROM risk_scores
GROUP BY sector, risk_tier
ORDER BY sector, 
         CASE risk_tier 
             WHEN 'Low' THEN 1 
             WHEN 'Moderate' THEN 2 
             WHEN 'Elevated' THEN 3 
             WHEN 'High' THEN 4 
         END;

-- 2. Highest-risk companies
SELECT
    company_name,
    sector,
    region,
    ROUND(esg_risk_percentile, 1) AS risk_pctile,
    risk_tier,
    ROUND(ghg_intensity_tco2e_per_musd, 2) AS intensity
FROM risk_scores
ORDER BY esg_risk_percentile DESC
LIMIT 15;

-- 3. Regional risk concentration
SELECT
    region,
    COUNT(*) AS n,
    ROUND(AVG(esg_risk_percentile), 1) AS avg_risk,
    SUM(CASE WHEN risk_tier IN ('Elevated', 'High') THEN 1 ELSE 0 END) AS elevated_or_high
FROM risk_scores
GROUP BY region
ORDER BY avg_risk DESC;

-- 4. Sector average risk score
SELECT
    sector,
    COUNT(*) AS n,
    ROUND(AVG(esg_risk_percentile), 1) AS avg_risk_pctile,
    ROUND(AVG(ghg_intensity_tco2e_per_musd), 2) AS avg_intensity
FROM risk_scores
GROUP BY sector
ORDER BY avg_risk_pctile DESC;
