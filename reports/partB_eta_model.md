# Part B — Delivery-time (ETA) regression

## Business framing and decision protocol

The customer-facing decision is to show a delivery-time estimate that is useful and trustworthy at the initial order/checkout moment. The target is `delivery_time_min`; this is a supervised regression problem. The primary metric is root mean squared error (RMSE), in minutes, which penalizes large misses more strongly than small ones.

The baseline predicts the **training-set mean** for every order. Its held-out test RMSE is **14.783 min** (reporting only; it was not used for model selection). Success requires the final model to reduce test RMSE by at least 30% against that baseline. The `FINAL` experiment-log row reports **6.014 min**, a reduction of **59.3%**; it **meets** the target.

[`data/train.csv`](../data/train.csv) was split once, with `train_test_split(test_size=0.2, random_state=42)`, into the ETA fit subset and a held-out ETA validation subset. All cross-validation, candidate comparisons, random-forest reporting, and XGBoost early stopping use this split: CV folds are created only inside the 80% fit subset, while validation metrics use the same untouched 20%. Test data did not influence selection and were evaluated only after selection for the explicitly requested baseline/random-forest reporting figures and the single final model. The selected model is then refit on all training rows before final test scoring. The training file SHA-256 used in every log row is `0ca2308c04c9c8a966937281e5c9b456884a2c8154c352487b08ac1bdc567a28`.

## Features, preprocessing, and leakage register

[`build_features`](../src/features.py#L16) in [`src/features.py`](../src/features.py) joins [`restaurants.csv`](../data/restaurants.csv); extracts hour, the 19:00–21:00 inclusive peak flag, and cyclical sine/cosine; looks up each restaurant's training-order frequency (unknown IDs map to 0); and makes `distance_rain_km` plus the short/medium/long distance bin. The frequency counts are computed once as `train["restaurant_id"].value_counts().to_dict()`. This is target-free, so using all training rows (including the internal validation rows) is acceptable; the dictionary is stored as the `FunctionTransformer`'s `kw_args` in the fitted pipeline and is never recomputed from serving data.

Every model is a scikit-learn pipeline whose first step is `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, followed by a column transformer. Numeric fields receive median imputation and standard scaling; categorical fields receive most-frequent imputation and one-hot encoding with unknown values ignored. Linear regression, KNN, Ridge, Lasso and ElasticNet use `drop="first"`; tree models keep all one-hot categories. All imputation, scaling, and category statistics are fitted within training folds or on training rows only. The fitted linear-family design matrix has rank **31** for **31** columns including the intercept (full column rank).

| Feature | Input |
|---|---|
| Numeric | `items`, `order_value_inr`, `distance_km`, `promo_used`, `is_value_outlier`, `restaurant_order_count`, `hour`, `peak_hour`, `hour_sin`, `hour_cos`, `distance_rain_km`, `rating`, `avg_prep_min`, `price_tier` |
| Categorical | `city`, `weather`, `payment_mode`, `distance_band`, `cuisine` |

Leakage register for every excluded `orders.csv` field:

| orders.csv column | Decision | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Order identifier only; not predictive at serving and risks memorization. |
| `customer_id` | Excluded | Customer key is not a stable behavioral signal and customer-profile joins are out of scope for this initial ETA. |
| `prep_time_min` | Excluded | Excluded: this is realized kitchen preparation time and is not known when the initial checkout ETA is shown. |
| `rider_load` | Excluded | Excluded: realized rider assignment/load is not guaranteed to be available when the initial checkout ETA is shown. |
| `delivery_time_min` | Excluded | Target; including it would directly leak the outcome. |
| `cancelled` | Excluded | Post-order outcome and a separate target; unavailable at initial ETA. |
| `refund_issued` | Excluded | Recorded after the outcome and therefore direct post-outcome leakage. |

In particular, `prep_time_min` and `rider_load` are excluded because they are actual process/assignment observations rather than dependable information available when the initial customer-facing estimate is shown. Serving must provide the following source inputs and let the saved pipeline engineer them: `restaurant_id` as training-order frequency plus joined restaurant attributes; `order_ts` hour/peak/sine/cosine; `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, `promo_used`, and `is_value_outlier`; derived distance-by-rain interaction and distance bin.

## Linear and distance-based models

The ordinary least-squares linear-regression model's three largest coefficients by absolute magnitude are below. Numeric coefficients are minutes per one training-standard-deviation change. A one-hot coefficient is a difference from the named first-category baseline, not an absolute effect. Baseline categories are `{"city": "Bengaluru", "cuisine": "Biryani", "distance_band": "long", "payment_mode": "card", "weather": "clear"}`.

| Feature | Coefficient | Interpretation |
| --- | --- | --- |
| `categorical__weather_heavy_rain` | 13.889 | `heavy_rain` dummy: 13.889 min relative to baseline `clear` |
| `numeric__distance_km` | 11.182 | `distance_km`: 11.182 min per one training-set standard deviation |
| `categorical__weather_rain` | 5.966 | `rain` dummy: 5.966 min relative to baseline `clear` |

The KNN model uses scaled numeric features and the linear-family drop-first encoding. The following table reports the required odd values of k, their 5-fold CV RMSE on the ETA fit subset, and their shared ETA-validation result. The CV-selected k is **11**.

| k | Mean 5-fold CV RMSE (min) | SD (min) | ETA validation RMSE (min) |
| --- | --- | --- | --- |
| 3 | 8.390 | 0.065 | 8.489 |
| 5 | 7.999 | 0.114 | 8.132 |
| 7 | 7.841 | 0.157 | 8.001 |
| 9 | 7.753 | 0.173 | 7.954 |
| 11 | 7.729 | 0.159 | 7.957 |
| 13 | 7.729 | 0.132 | 7.919 |
| 15 | 7.730 | 0.134 | 7.900 |
| 17 | 7.745 | 0.126 | 7.904 |
| 19 | 7.762 | 0.141 | 7.930 |
| 21 | 7.789 | 0.144 | 7.950 |
| 23 | 7.805 | 0.151 | 7.972 |
| 25 | 7.828 | 0.160 | 7.995 |
| 27 | 7.839 | 0.159 | 7.986 |
| 29 | 7.848 | 0.152 | 7.982 |
| 31 | 7.856 | 0.155 | 8.015 |

## Regularization

Ridge, Lasso and ElasticNet were each selected by 5-fold CV over logarithmic alpha grids (at least eight strengths). Best-by-CV strengths: **Ridge** `{"alpha": 1.6681005372000592}`, **Lasso** `{"alpha": 0.03162277660168379}`, **ElasticNet** `{"alpha": 0.0031622776601683794, "l1_ratio": 0.5}`. Lasso sets **15** coefficients exactly to zero at its CV-selected strength: `numeric__items`, `numeric__order_value_inr`, `numeric__hour_cos`, `categorical__city_Delhi`, `categorical__city_Hyderabad`, `categorical__city_Mumbai`, `categorical__city_Pune`, `categorical__payment_mode_cod`, `categorical__payment_mode_wallet`, `categorical__distance_band_medium`, `categorical__distance_band_short`, `categorical__cuisine_Chinese`, `categorical__cuisine_Desserts`, `categorical__cuisine_North Indian`, `categorical__cuisine_Pizza`. A zeroed dummy means no fitted difference from its baseline category under this model. L1 regularization can drive coefficients exactly to zero; Ridge's L2 penalty shrinks coefficients continuously but does not generally make them exactly zero.

### Ridge

| Parameters | Mean 5-fold CV RMSE (min) | SD (min) | ETA validation RMSE (min) |
| --- | --- | --- | --- |
| {"alpha": 0.01} | 5.992 | 0.155 | 6.179 |
| {"alpha": 0.03593813663804628} | 5.992 | 0.155 | 6.179 |
| {"alpha": 0.1291549665014884} | 5.992 | 0.155 | 6.179 |
| {"alpha": 0.464158883361278} | 5.992 | 0.155 | 6.180 |
| {"alpha": 1.6681005372000592} | 5.992 | 0.156 | 6.180 |
| {"alpha": 5.994842503189409} | 5.992 | 0.156 | 6.183 |
| {"alpha": 21.544346900318846} | 5.997 | 0.157 | 6.195 |
| {"alpha": 77.42636826811278} | 6.040 | 0.159 | 6.247 |
| {"alpha": 278.2559402207126} | 6.210 | 0.156 | 6.419 |
| {"alpha": 1000.0} | 6.591 | 0.144 | 6.755 |
### Lasso

| Parameters | Mean 5-fold CV RMSE (min) | SD (min) | ETA validation RMSE (min) |
| --- | --- | --- | --- |
| {"alpha": 0.001} | 5.991 | 0.155 | 6.179 |
| {"alpha": 0.0031622776601683794} | 5.989 | 0.155 | 6.178 |
| {"alpha": 0.01} | 5.985 | 0.156 | 6.177 |
| {"alpha": 0.03162277660168379} | 5.982 | 0.157 | 6.184 |
| {"alpha": 0.1} | 6.019 | 0.161 | 6.242 |
| {"alpha": 0.31622776601683794} | 6.289 | 0.161 | 6.562 |
| {"alpha": 1.0} | 6.854 | 0.161 | 7.146 |
| {"alpha": 3.1622776601683795} | 8.652 | 0.238 | 8.916 |
| {"alpha": 10.0} | 13.425 | 0.416 | 13.600 |
### ElasticNet

| Parameters | Mean 5-fold CV RMSE (min) | SD (min) | ETA validation RMSE (min) |
| --- | --- | --- | --- |
| {"alpha": 0.001, "l1_ratio": 0.5} | 5.991 | 0.156 | 6.181 |
| {"alpha": 0.0031622776601683794, "l1_ratio": 0.5} | 5.991 | 0.156 | 6.187 |
| {"alpha": 0.01, "l1_ratio": 0.5} | 5.999 | 0.158 | 6.210 |
| {"alpha": 0.03162277660168379, "l1_ratio": 0.5} | 6.062 | 0.158 | 6.299 |
| {"alpha": 0.1, "l1_ratio": 0.5} | 6.261 | 0.154 | 6.525 |
| {"alpha": 0.31622776601683794, "l1_ratio": 0.5} | 6.677 | 0.143 | 6.935 |
| {"alpha": 1.0, "l1_ratio": 0.5} | 7.897 | 0.155 | 8.108 |
| {"alpha": 3.1622776601683795, "l1_ratio": 0.5} | 10.707 | 0.252 | 10.864 |
| {"alpha": 10.0, "l1_ratio": 0.5} | 13.606 | 0.363 | 13.772 |

## Tree ensembles and feature importance

The random-forest randomized search sampled **20** configurations. The best-by-CV configuration was `{"max_depth": 8, "max_features": 0.8, "min_samples_leaf": 10, "n_estimators": 100}`. Its fit on the 80% ETA fit subset used out-of-bag scoring: OOB R-squared **0.813**, versus R-squared **0.805** on the shared 20% ETA validation subset and **0.822** on test (reporting only; not used for selection). The validation RMSE of this chosen-by-CV forest fit is 6.474 min.

Random-forest top five impurity-based importances:

| Transformed feature | Impurity importance |
| --- | --- |
| numeric__distance_km | 0.62230 |
| numeric__avg_prep_min | 0.12610 |
| categorical__distance_band_long | 0.07388 |
| numeric__distance_rain_km | 0.06019 |
| numeric__peak_hour | 0.02660 |

Random-forest top five permutation importances on the ETA validation subset (increase in RMSE, minutes):

| Input feature | Mean RMSE increase (min) | SD (min) |
| --- | --- | --- |
| distance_km | 10.783 | 0.211 |
| restaurant_id | 2.673 | 0.096 |
| weather | 2.190 | 0.075 |
| order_ts | 0.716 | 0.023 |
| city | 0.001 | 0.001 |

These rankings can disagree because impurity importance favors features with many possible split points and shares credit among correlated predictors, whereas permutation importance measures the validation-score change after disrupting one input.

XGBoost early stopping used only the shared ETA validation subset, with no early-stopping estimator inside cross-validation. Its best iteration was **199** (zero-based). The final refit uses that many-plus-one boosting rounds and no validation data.

## Validation comparison and experiment tracking

| Candidate | ETA validation RMSE (min) |
| --- | --- |
| Linear regression | 6.179 |
| Best KNN (k=11) | 7.957 |
| Ridge | 6.180 |
| Lasso | 6.184 |
| ElasticNet | 6.187 |
| Best random forest | 6.474 |
| XGBoost early stop | 6.257 |

Validation comparison rows for Ridge, Lasso, and ElasticNet use their CV-selected strengths. Across the individually validation-scored configurations, the selected final candidate is **Lasso** with parameters `{"alpha": 0.01}`.

[`experiments/experiment_log.csv`](../experiments/experiment_log.csv) records **67** runs with the required schema. It contains the baseline, linear and KNN sweeps, every regularization-grid point, all 20 randomized-forest configurations, the XGBoost early-stop run, and exactly one `FINAL` row. Only `FINAL` contains test RMSE/MAE/R-squared; baseline and forest test figures above are report-only. The `FINAL` row's validation RMSE (**6.177 min**) is the validation score from the selected configuration fit on the ETA fit subset before refitting on all training rows.

## Final test error and segment analysis

On the test set, actual-minus-predicted residual mean is **-0.146 min** and sample standard deviation is **6.014 min**. Final RMSE is **6.014 min**, MAE is **4.638 min**, and R-squared is **0.834**. In business terms, the average absolute miss is about **4.638 minutes**; the RMSE is more sensitive to unusually large misses.

Test RMSE by city:

| City | Test RMSE (min) | Orders |
| --- | --- | --- |
| Bengaluru | 6.108 | 496 |
| Delhi | 5.751 | 424 |
| Hyderabad | 5.765 | 438 |
| Mumbai | 6.215 | 541 |
| Pune | 6.133 | 493 |

Distance segments use short `distance_km <= 3`, medium `3 < distance_km <= 7`, and long `distance_km > 7`; missing distances are excluded from those bands and reported separately. Residual standard deviations use sample standard deviation (`ddof=1`).

| Distance segment | Test RMSE (min) | Residual SD (min) | Orders |
| --- | --- | --- | --- |
| Short (<=3 km) | 4.935 | 4.918 | 903 |
| Medium (>3-7 km) | 5.708 | 5.710 | 1058 |
| Long (>7 km) | 6.584 | 6.593 | 330 |
| Distance missing | 12.492 | 12.489 | 101 |

Across the measured distance bands, RMSE **widens** from short to long deliveries (4.935 to 6.584 min); communicate the estimate as an estimate rather than a guaranteed arrival time, and consider distance-aware uncertainty messaging. The least reliable reported segment by RMSE is **Distance missing**.

Limitations: this is historical observational data, so changes in traffic, restaurant operations, rider availability, or weather patterns can degrade accuracy, and the initial estimate intentionally omits realized preparation time and rider load. Segment RMSEs vary, with the highest-error segment identified above; missing-distance orders also rely on imputation and may be less predictable than fully observed orders.

## Part E — Serving and saved artefact

The final saved object is the complete fitted preprocessing-and-model pipeline at [`models/eta_pipeline.joblib`](../models/eta_pipeline.joblib); use its `.predict()` method on raw order-like rows containing the serving inputs listed above, rather than applying a separate preprocessing path. Verified serialized size: **3,619 bytes (0.00 MiB)**; SHA-256: `0193dffc854319988b80d6c10d029574de6c090d2eb88e001361c5f04b009682`. The artefact is under 25 MB: **True**.

**Never load a model file from an untrusted source**: pickle-based formats such as joblib can execute code when deserialized.
