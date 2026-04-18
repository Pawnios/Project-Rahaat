import pandas as pd


def compute_hotspots(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["poor_or_worse_day"] = (temp["aqi"] > 200).astype(int)

    summary = (
        temp.groupby("area", as_index=False)
        .agg(
            avg_aqi=("aqi", "mean"),
            poor_or_worse_days=("poor_or_worse_day", "sum"),
            total_days=("date", "count"),
        )
    )
    summary["poor_or_worse_ratio"] = summary["poor_or_worse_days"] / summary["total_days"]
    summary = summary.sort_values(["poor_or_worse_ratio", "avg_aqi"], ascending=False)
    return summary


def compute_intervention_priorities(df: pd.DataFrame) -> pd.DataFrame:
    hotspots = compute_hotspots(df)

    latest_meta = (
        df[["area", "population_density_index", "sensitive_site_index", "income_vulnerability_index"]]
        .drop_duplicates("area")
    )

    merged = hotspots.merge(latest_meta, on="area", how="left")

    merged["priority_score"] = (
        0.45 * merged["poor_or_worse_ratio"] * 100
        + 0.25 * merged["population_density_index"]
        + 0.20 * merged["sensitive_site_index"]
        + 0.10 * merged["income_vulnerability_index"]
    )

    merged["recommended_action"] = merged["priority_score"].apply(_recommend_action)
    return merged.sort_values("priority_score", ascending=False)


def _recommend_action(score: float) -> str:
    if score >= 75:
        return "High urgency: hyperlocal alerts, school protection protocol, mask outreach"
    if score >= 65:
        return "Medium urgency: community awareness and commute-hour advisories"
    return "Monitor: targeted awareness campaigns and weekly review"
