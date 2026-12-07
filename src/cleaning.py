import random
from math import floor
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype


ROOT = Path(__file__).resolve().parents[1]
_MISSING_COUNT_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]
_EXPECTED_CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
}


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
        cleaned = cleaned.loc[cleaned["items"] >= 1]
    if "distance_km" in cleaned.columns:
        cleaned = cleaned.loc[
            cleaned["distance_km"].isna() | cleaned["distance_km"].gt(0)
        ]
    record("Remove impossible values")

    assert not cleaned.duplicated().any(), "Cleaned orders contain duplicate rows"
    assert set(cleaned["city"].unique()) == _EXPECTED_CITIES, (
        "Cleaned city values do not match the five expected cities"
    )
    assert cleaned["items"].ge(1).all(), "Every order must contain at least one item"
    assert cleaned["distance_km"].dropna().gt(0).all(), (
        "Present distances must be positive"
    )
    assert cleaned["order_ts"].notna().all(), "Every order timestamp must parse"
    assert cleaned["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
        inclusive="both",
    ).all(), "Order timestamps must be within the required date range"
    assert is_numeric_dtype(cleaned["order_value_inr"]), (
        "order_value_inr must be numeric"
    )

    report_path = ROOT / "reports" / "partA_data_audit.md"
    report = [
        "# Part A Data Audit",
        "",
        f"Cleaned row count: {len(cleaned):,}.",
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


def split_train_test(cleaned, test_fraction=0.2, seed=42):
    """Split orders reproducibly while preserving the cancelled proportions."""
    assert 0 < test_fraction < 1
    assert cleaned["cancelled"].notna().all()

    class_positions = cleaned.groupby("cancelled", sort=True).indices
    total_test_count = round(len(cleaned) * test_fraction)
    allocations = {
        label: floor(len(positions) * test_fraction)
        for label, positions in class_positions.items()
    }
    remaining = total_test_count - sum(allocations.values())
    remainder_order = sorted(
        class_positions,
        key=lambda label: (
            -(len(class_positions[label]) * test_fraction - allocations[label]),
            label,
        ),
    )
    for label in remainder_order[:remaining]:
        allocations[label] += 1

    rng = random.Random(seed)
    test_positions = []
    train_positions = []
    for label, positions in class_positions.items():
        shuffled = list(positions)
        rng.shuffle(shuffled)
        class_test_count = allocations[label]
        test_positions.extend(shuffled[:class_test_count])
        train_positions.extend(shuffled[class_test_count:])
    rng.shuffle(test_positions)
    rng.shuffle(train_positions)

    train = cleaned.iloc[train_positions].reset_index(drop=True)
    test = cleaned.iloc[test_positions].reset_index(drop=True)
    assert len(train) + len(test) == len(cleaned)
    assert len(test) == total_test_count
    return train, test


def flag_outliers(train, test):
    """Flag value outliers using interquartile fences learned from training."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    flagged = []
    for frame in (train.copy(), test.copy()):
        is_outlier = frame["order_value_inr"].lt(lower_fence) | frame[
            "order_value_inr"
        ].gt(upper_fence)
        frame["is_value_outlier"] = is_outlier.fillna(False).astype("int8")
        flagged.append(frame)

    train_flagged, test_flagged = flagged
    print(
        "Value outliers flagged: "
        f"train={int(train_flagged['is_value_outlier'].sum())}, "
        f"test={int(test_flagged['is_value_outlier'].sum())}"
    )
    return train_flagged, test_flagged


def impute_train_test(train, test):
    """Learn numeric medians and the weather mode from training only."""
    train = train.copy()
    test = test.copy()
    numeric_columns = train.select_dtypes(include="number").columns
    medians = train[numeric_columns].median()
    for column in numeric_columns:
        median = medians[column]
        if pd.isna(median) and train[column].isna().any():
            raise ValueError(f"Cannot impute {column}: training median is missing")
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)

    weather_modes = train["weather"].mode(dropna=True)
    if weather_modes.empty:
        raise ValueError("Cannot impute weather: training mode is missing")
    weather_mode = weather_modes.iloc[0]
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    assert not train.isna().any().any(), "Training data still contain missing values"
    assert not test.isna().any().any(), "Test data still contain missing values"
    return train, test


def build_training_summaries(train_imputed):
    """Join training orders to dimensions and build requested city summaries."""
    restaurants = pd.read_csv(ROOT / "data" / "restaurants.csv")
    customers = pd.read_csv(ROOT / "data" / "customers.csv").drop(
        columns=["city"]
    )
    merged = train_imputed.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )

    assert not merged["_merge_restaurant"].eq("left_only").any(), (
        "Some orders have no matching restaurant"
    )
    assert not merged["_merge_customer"].eq("left_only").any(), (
        "Some orders have no matching customer"
    )

    city_weather_summary = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
    )
    city_late_delivery_pct = (
        merged.assign(delivery_over_60=merged["delivery_time_min"].gt(60))
        .groupby("city", as_index=False)
        .agg(
            pct_delivery_over_60=("delivery_over_60", "mean"),
        )
    )
    city_late_delivery_pct["pct_delivery_over_60"] *= 100

    return merged, city_weather_summary, city_late_delivery_pct


def main():
    data_dir = ROOT / "data"
    raw_orders = pd.read_csv(
        data_dir / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )
    cleaned = clean_orders(raw_orders)
    print(f"Cleaned row count: {len(cleaned):,}")

    train, test = split_train_test(cleaned, test_fraction=0.2, seed=42)
    train, test = flag_outliers(train, test)
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)

    train_imputed, test_imputed = impute_train_test(train, test)
    train_imputed.to_csv(data_dir / "train_imputed.csv", index=False)
    test_imputed.to_csv(data_dir / "test_imputed.csv", index=False)

    _, city_weather_summary, city_late_delivery_pct = build_training_summaries(
        train_imputed
    )
    city_weather_summary.to_csv(data_dir / "city_weather_summary.csv", index=False)
    city_late_delivery_pct.to_csv(
        data_dir / "city_late_delivery_pct.csv", index=False
    )
    print(city_weather_summary.to_string(index=False))
    print(city_late_delivery_pct.to_string(index=False))


if __name__ == "__main__":
    main()
