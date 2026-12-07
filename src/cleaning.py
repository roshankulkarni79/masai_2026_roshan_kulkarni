from pathlib import Path

import pandas as pd

df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
_MISSING_COUNT_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def clean_orders(df):
    """Clean raw orders and write row/missing-value counts to the audit report."""
    cleaned = df.copy()
    audit = []

    def record(step):
        columns = [
            column
            for column in _MISSING_COUNT_COLUMNS
            if column in cleaned.columns
        ]
        missing_count = int(cleaned[columns].isna().sum().sum()) if columns else 0
        audit.append((step, len(cleaned), missing_count))

    cleaned = cleaned.drop_duplicates(keep="first")
    record("Remove exact duplicate rows")

    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    if "city" in cleaned.columns:
        cleaned["city"] = (
            cleaned["city"].str.title().replace({"Bangalore": "Bengaluru"})
        )
    if "weather" in cleaned.columns:
        cleaned["weather"] = cleaned["weather"].replace("NA", pd.NA)
    record("Standardize strings")

    if "order_value_inr" in cleaned.columns:
        values = (
            cleaned["order_value_inr"]
            .astype("string")
            .str.replace(r"(?i)^INR\s*", "", regex=True)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        cleaned["order_value_inr"] = pd.to_numeric(
            values, errors="coerce"
        ).astype(float)
    if "order_ts" in cleaned.columns:
        year_first = pd.to_datetime(
            cleaned["order_ts"],
            format="%Y-%m-%d %H:%M",
            errors="coerce",
        )
        day_first = pd.to_datetime(
            cleaned["order_ts"],
            format="%d/%m/%Y %H:%M",
            errors="coerce",
        )
        cleaned["order_ts"] = year_first.fillna(day_first)
    record("Correct data types")

    if "items" in cleaned.columns:
        cleaned = cleaned.loc[cleaned["items"] != 0]
    if "distance_km" in cleaned.columns:
        cleaned = cleaned.loc[~(cleaned["distance_km"] < 0)]
    record("Remove impossible values")

    report_path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "partA_data_audit.md"
    )
    report = [
        "# Part A Data Audit",
        "",
        "Counts recorded after each `clean_orders` step.",
        "",
        "| Cleaning step | Rows | Missing cells "
        "(`distance_km`, `prep_time_min`, `rider_load`, `weather`) |",
        "| --- | ---: | ---: |",
    ]
    report.extend(
        f"| {step} | {row_count} | {missing_count} |"
        for step, row_count, missing_count in audit
    )
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    return cleaned