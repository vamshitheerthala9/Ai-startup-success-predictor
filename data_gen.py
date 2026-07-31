"""
Synthetic startup dataset generator.

Mirrors the feature set engineered in the original R/Crunchbase analysis
(objects, funding_rounds, milestones, relationships, acquisitions, offices, etc.)
so the notebook / app can run end-to-end without needing the original
Kaggle "startup-investments" CSVs.

If you have the real Crunchbase-style CSVs, skip this generator and load
your own `finale_no_na`-equivalent DataFrame with the same column names —
everything downstream (feature selection, modeling, app) will work unchanged.
"""

import numpy as np
import pandas as pd

CATEGORY_CODES = [
    "software", "web", "ecommerce", "games_video", "mobile", "biotech",
    "hardware", "advertising", "social", "cleantech", "semiconductor",
    "other",
]

MACRO_SECTOR_MAP = {
    "software": "digital", "web": "digital", "ecommerce": "digital",
    "games_video": "digital", "mobile": "technology", "hardware": "technology",
    "semiconductor": "technology", "biotech": "technology",
    "advertising": "other", "social": "other", "cleantech": "other",
    "other": "other",
}

MACRO_AREAS = [
    "NORTH AMERICA", "NORTH EUROPE", "WEST EUROPE", "SOUTH EUROPE",
    "MIDDLE EAST", "SOUTH ASIA", "EAST ASIA", "SOUTH AMERICA",
    "SOUTH-EAST ASIA", "OCEANIA", "NORTH ASIA (Russia)", "AFRICA",
    "CENTRAL AMERICA",
]

# rough relative prevalence, loosely matching the shares seen in the report
MACRO_AREA_WEIGHTS = [0.62, 0.08, 0.06, 0.02, 0.02, 0.017, 0.016, 0.011,
                      0.009, 0.008, 0.006, 0.003, 0.001]
MACRO_AREA_WEIGHTS = np.array(MACRO_AREA_WEIGHTS) / np.sum(MACRO_AREA_WEIGHTS)


def generate_startup_dataset(n=8000, seed=42):
    """Generate a synthetic but structurally realistic startup dataset.

    Status is generated from a latent "success score" built out of the
    same drivers the original analysis flagged as informative (funding
    total, milestones, relationships, funding rounds, foundation date,
    acquisitions made, sector, region), so the resulting dataset has a
    learnable, interpretable signal instead of pure noise.
    """
    rng = np.random.default_rng(seed)

    category_code = rng.choice(CATEGORY_CODES, size=n,
                                p=_category_weights())
    macro_sector = np.array([MACRO_SECTOR_MAP[c] for c in category_code])
    macro_area = rng.choice(MACRO_AREAS, size=n, p=MACRO_AREA_WEIGHTS)

    founded_year = rng.integers(1995, 2014, size=n)
    age = 2014 - founded_year

    investment_rounds = rng.poisson(1.3, size=n)
    invested_companies = rng.poisson(0.15, size=n)
    funding_rounds = np.clip(
        investment_rounds + rng.poisson(0.4, size=n), 0, 15
    )
    milestones = rng.poisson(0.9, size=n)
    relationships = rng.poisson(3.5, size=n) + (milestones > 2) * rng.poisson(2, size=n)
    num_acquisitions_made = rng.poisson(0.08, size=n)
    num_products = rng.poisson(0.3, size=n)

    # funding_total: heavy-tailed, correlated with rounds/age
    base_funding = rng.lognormal(mean=12.5, sigma=1.8, size=n)
    funding_total_usd = base_funding * (1 + 0.6 * funding_rounds) * (1 + 0.05 * age)
    no_funding_mask = rng.random(n) < 0.35
    funding_total_usd[no_funding_mask] = 0.0
    log_fund_tot = np.log1p(funding_total_usd)

    person_financed = (rng.random(n) < 0.35).astype(int)
    startup_financed = (rng.random(n) < 0.12).astype(int)
    fin_org_financed = (rng.random(n) < 0.55).astype(int)

    # ---- latent success score -> status ----
    sector_bonus = np.where(macro_sector == "technology", 0.35,
                    np.where(macro_sector == "digital", 0.15, 0.0))
    region_bonus = np.select(
        [macro_area == "EAST ASIA", macro_area == "NORTH AMERICA",
         macro_area == "OCEANIA", macro_area == "NORTH ASIA (Russia)"],
        [0.5, 0.25, -0.35, -0.5],
        default=0.0,
    )

    score = (
        0.35 * np.log1p(funding_total_usd)
        + 0.55 * milestones
        + 0.30 * relationships
        + 0.20 * funding_rounds
        + 0.40 * num_acquisitions_made
        + 0.10 * age
        + 0.4 * fin_org_financed
        + sector_bonus * 5
        + region_bonus * 5
        - 0.15 * num_products
        + rng.normal(0, 3.5, size=n)
    )

    # Convert score into 4-way status via quantile-based thresholds,
    # then push most low/mid scores to "operating" (matches the strong
    # class imbalance documented in the original report).
    closed_thresh = np.quantile(score, 0.09)
    ipo_thresh = np.quantile(score, 0.985)
    acquired_thresh = np.quantile(score, 0.90)

    status = np.full(n, "operating", dtype=object)
    status[score <= closed_thresh] = "closed"
    status[score >= ipo_thresh] = "ipo"
    status[(score >= acquired_thresh) & (status == "operating")] = "acquired"

    df = pd.DataFrame({
        "category_code": category_code,
        "macro_sector": macro_sector,
        "macro_area": macro_area,
        "founded_year": founded_year,
        "age": age,
        "investment_rounds": investment_rounds,
        "invested_companies": invested_companies,
        "funding_rounds": funding_rounds,
        "milestones": milestones,
        "relationships": relationships,
        "num_acquisitions_made": num_acquisitions_made,
        "num_products": num_products,
        "log_fund_tot": log_fund_tot,
        "person_financed": person_financed,
        "startup_financed": startup_financed,
        "fin_org_financed": fin_org_financed,
        "status": status,
    })
    return df


def _category_weights():
    # software dominates heavily, as in the original report
    w = np.array([50, 18, 10, 7, 6, 3, 2.5, 1.5, 1, 0.6, 0.3, 4.1])
    return w / w.sum()


if __name__ == "__main__":
    d = generate_startup_dataset()
    print(d.shape)
    print(d["status"].value_counts())
    print(d.head())
