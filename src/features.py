from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(ROOT / "data" / "restaurants.csv")


def build_features(df, freq_counts):
    """Create serving-time ETA features, joining restaurant attributes."""
    features = df.copy()
    features["restaurant_id"] = pd.to_numeric(
        features["restaurant_id"], errors="coerce"
    )
    features["restaurant_order_count"] = (
        features["restaurant_id"].map(freq_counts).fillna(0)
    )
    features = features.merge(
        _restaurants(),
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    order_time = pd.to_datetime(features["order_ts"], format="mixed", errors="coerce")
    features["hour"] = order_time.dt.hour
    features["peak_hour"] = features["hour"].between(19, 21).astype("int8")
    features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24)
    features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24)

    rain = features["weather"].isin(["rain", "heavy_rain"]).astype("int8")
    features["distance_rain_km"] = features["distance_km"] * rain
    features["distance_band"] = pd.cut(
        features["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
        right=True,
    ).astype("object")

    return features[
        [
            "city",
            "items",
            "order_value_inr",
            "distance_km",
            "weather",
            "payment_mode",
            "promo_used",
            "is_value_outlier",
            "restaurant_order_count",
            "hour",
            "peak_hour",
            "hour_sin",
            "hour_cos",
            "distance_rain_km",
            "distance_band",
            "cuisine",
            "rating",
            "avg_prep_min",
            "price_tier",
        ]
    ]
