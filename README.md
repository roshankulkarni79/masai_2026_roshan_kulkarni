# masai_2026_roshan_kulkarni

| File | Columns and Meaning |
| :--- | :--- |
| `orders.csv` *(raw, deliberately dirty)* | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces, and the spelling "Bangalore"; `items` number of items; `order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (`0`/`1`); `delivery_time_min` target of Part B, Stage 1 (ETA); `cancelled` (`0`/`1`) target of Part B, Stage 2 (cancellation risk); `refund_issued` (`0`/`1`) recorded after the order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (`1` to `3`). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (`1` to `5`). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each. |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C. |

## Order cleaning outputs

Run `python src/cleaning.py` from the repository root to clean the 11,960 valid
orders, assert the required data-quality checks, and create a reproducible
80/20 split stratified by `cancelled` (seed 42). Training-derived outlier flags
are saved with the original missing values in `data/train.csv` and
`data/test.csv`. Training-only median and weather-mode imputations are saved
separately in `data/train_imputed.csv` and `data/test_imputed.csv`. The script
also writes `data/city_weather_summary.csv` and
`data/city_late_delivery_pct.csv`, computed from joined imputed training data.
