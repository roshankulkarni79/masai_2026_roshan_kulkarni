# Part B — Order-time cancellation-risk classifier

## Framing and class imbalance

The positive class is `cancelled = 1`; the negative class is a completed/non-cancelled order. The classifier estimates the probability of cancellation at order time so operations can proactively confirm higher-risk orders.

| Split | Completed (0) | Cancelled (1) | Positive rate |
|---|---:|---:|---:|
| Training | 8,942 | 626 | 6.54% |
| Test | 2,235 | 157 | 6.56% |

On the test set, a "never cancelled" classifier has accuracy **0.9344**. The no-skill precision-recall baseline (constant probability equal to test prevalence) has PR-AUC / average precision **0.0656**.

Accuracy is misleading because predicting every order as completed already scores highly while finding no cancellations; ROC-AUC can also obscure the low precision and operational burden among the rare positive predictions. Precision-recall AUC focuses on positive-class retrieval and is therefore the preferred headline ranking metric for this imbalanced problem.

## Leakage audit

A plain default logistic regression that includes both `refund_issued` and `delivery_time_min` as features achieves test ROC-AUC **0.9963**. This is a deliberately invalid reporting-only leakage demonstration: the refund is recorded after an order outcome and delivery time is a future realized outcome, neither is available at order time. They are excluded from all subsequent models.

| `orders.csv` column | Decision | Order-time availability / reason |
|---|---|---|
| `order_id` | Excluded | Identifier only; not a stable order-time signal. |
| `customer_id` | Excluded | Identifier is not joined to customer attributes in this serving model. |
| `delivery_time_min` | Excluded | Future realized delivery outcome; unavailable at order time and used only in the deliberate leakage demonstration. |
| `refund_issued` | Excluded | Refund is issued after the cancellation/outcome; unavailable at order time and used only in the leakage demonstration. |
| `cancelled` | Excluded | Classification target. |
| `prep_time_min` | Excluded | Realized preparation time is not known when the order-time prediction is made. |
| `rider_load` | Excluded | Actual rider assignment/load is not guaranteed to be available at order time. |

The leak-free serving feature builder is [`build_features`](../src/features.py#L16), also used by the ETA pipeline. It joins restaurant attributes, uses the training-only restaurant-frequency dictionary, and derives time, weather interaction, and distance-bin features. The linear-family models use scaled numeric features and drop-first one-hot encoding; tree models use full one-hot encoding. Imputation, scaling, and categories are fit within training folds or on the complete training set for final fits.

## Logistic regression at the default 0.5 threshold

Confusion matrices use rows as actual classes `[0, 1]` and columns as predicted classes `[0, 1]`.

| Logistic model | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default | 2231 | 4 | 155 | 2 | 0.3333 | 0.0127 | 0.0245 |
| Class-weighted | 1606 | 629 | 57 | 100 | 0.1372 | 0.6369 | 0.2257 |

The following hand calculations from each confusion matrix were asserted equal to scikit-learn's precision, recall, and F1:

Default: hand precision/recall/F1 0.3333/0.0127/0.0245; library 0.3333/0.0127/0.0245. Class-weighted: hand 0.1372/0.6369/0.2257; library 0.1372/0.6369/0.2257.

The positive probability is not the same as a class prediction: at threshold 0.5 only probabilities at least 0.5 become class 1. Five examples from the test set:

| Test order ID | Actual | Default class | Default probability | Weighted class | Weighted probability |
| --- | --- | --- | --- | --- | --- |
| 103558 | 0 | 0 | 0.0223 | 0 | 0.2150 |
| 108513 | 0 | 0 | 0.0363 | 0 | 0.3294 |
| 101288 | 0 | 0 | 0.0404 | 0 | 0.3627 |
| 101152 | 0 | 0 | 0.0222 | 0 | 0.2224 |
| 103618 | 0 | 0 | 0.0434 | 0 | 0.3936 |

## Stratified cross-validation comparison

All approaches used identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits. The SMOTE approach is an `imblearn.pipeline.Pipeline` ordered as `FunctionTransformer(build_features) -> preprocessing -> SMOTE -> LogisticRegression`; the sampler runs only in each fold's `fit` stage. Validation folds and test data are never resampled. For XGBoost, `scale_pos_weight` is the negative-to-positive ratio from the training labels, **14.2843**. Precision, recall, and F1 use each classifier's default 0.5 decision threshold; PR-AUC is average precision.

| Approach | Mean precision | Mean recall | Mean F1 | Mean PR-AUC | PR-AUC fold SD | Mean ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression (default) | 0.4105 | 0.0192 | 0.0366 | 0.2119 | 0.0190 | 0.7513 |
| Logistic regression (balanced) | 0.1384 | 0.6582 | 0.2287 | 0.2074 | 0.0202 | 0.7545 |
| Logistic regression + SMOTE | 0.1371 | 0.6502 | 0.2264 | 0.2105 | 0.0256 | 0.7522 |
| Random forest (balanced) | 0.1742 | 0.5143 | 0.2601 | 0.2071 | 0.0299 | 0.7452 |
| XGBoost (weighted) | 0.1658 | 0.5208 | 0.2515 | 0.2021 | 0.0292 | 0.7390 |

The highest mean PR-AUC is **Logistic regression (default)** (0.2119). The top-two mean difference is 0.0015 and the leading approach's fold standard deviation is 0.0190; the difference is less than one fold standard deviation, so these top approaches are a near-tie; selection still follows the requested highest mean PR-AUC criterion.

## Interpretable tree and pruning

The Gini tree has no depth limit. The pruned tree controls growth with `max_depth=4` and `min_samples_leaf=100`. Both are fitted on training data only; test PR-AUC is a reporting score.

| Decision tree | Train PR-AUC | Test PR-AUC | Train-test gap |
| --- | --- | --- | --- |
| Unpruned (Gini) | 1.0000 | 0.0709 | 0.9291 |
| Pruned (depth=4, leaf>=100) | 0.1926 | 0.1418 | 0.0508 |

The train-test PR-AUC gap changed from **0.9291** to **0.0508** after pruning (a change of **-0.8783**). Using training class proportions, hand-calculated root Gini is `1 - sum(p_k^2) = 0.122291609574`; the decision-tree library value is `0.122291609574`. The assertion within 1e-9 passed.

Pruned tree rules (exported with maximum printed depth 4):

```text
|--- categorical__payment_mode_cod <= 0.50
|   |--- numeric__distance_km <= 1.12
|   |   |--- numeric__order_value_inr <= 0.10
|   |   |   |--- numeric__distance_rain_km <= 1.33
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_rain_km >  1.33
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.10
|   |   |   |--- numeric__promo_used <= 0.44
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__promo_used >  0.44
|   |   |   |   |--- class: 0
|   |--- numeric__distance_km >  1.12
|   |   |--- numeric__order_value_inr <= -0.14
|   |   |   |--- numeric__hour_sin <= 0.51
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__hour_sin >  0.51
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.14
|   |   |   |--- numeric__promo_used <= 0.44
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__promo_used >  0.44
|   |   |   |   |--- class: 0
|--- categorical__payment_mode_cod >  0.50
|   |--- numeric__distance_km <= 1.53
|   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |--- numeric__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.10
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.05
|   |   |   |--- numeric__distance_km <= -0.34
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  -0.34
|   |   |   |   |--- class: 0
|   |--- numeric__distance_km >  1.53
|   |   |--- class: 0
```

## Threshold tuning using business costs

A false negative costs INR 120; a false positive costs INR 15. Thresholds from **0.05 through 0.95 in increments of 0.01** were evaluated on out-of-fold predicted probabilities for the training set using the best-mean-PR-AUC approach. Cost is `(120 * FN + 15 * FP) / number_of_orders * 1,000` INR per 1,000 orders. The cost-minimizing training OOF threshold is **0.10**.

| Threshold | OOF cost per 1,000 orders (INR) |
| --- | --- |
| 0.05 | 7454.54 |
| 0.06 | 6952.86 |
| 0.07 | 6661.27 |
| 0.08 | 6421.40 |
| 0.09 | 6183.11 |
| 0.10 | 6176.84 |
| 0.11 | 6183.11 |
| 0.12 | 6179.97 |
| 0.13 | 6339.88 |
| 0.14 | 6281.88 |
| 0.15 | 6374.37 |
| 0.16 | 6460.60 |
| 0.17 | 6534.28 |
| 0.18 | 6614.23 |
| 0.19 | 6702.03 |
| 0.20 | 6716.14 |
| 0.21 | 6739.65 |
| 0.22 | 6791.39 |
| 0.23 | 6857.23 |
| 0.24 | 6915.24 |
| 0.25 | 6938.75 |
| 0.26 | 6990.49 |
| 0.27 | 7006.17 |
| 0.28 | 6988.92 |
| 0.29 | 7043.79 |
| 0.30 | 7136.29 |
| 0.31 | 7197.43 |
| 0.32 | 7184.89 |
| 0.33 | 7208.40 |
| 0.34 | 7235.05 |
| 0.35 | 7277.38 |
| 0.36 | 7363.61 |
| 0.37 | 7427.88 |
| 0.38 | 7457.67 |
| 0.39 | 7525.08 |
| 0.40 | 7531.35 |
| 0.41 | 7523.52 |
| 0.42 | 7567.41 |
| 0.43 | 7614.44 |
| 0.44 | 7612.88 |
| 0.45 | 7622.28 |
| 0.46 | 7642.66 |
| 0.47 | 7661.48 |
| 0.48 | 7683.42 |
| 0.49 | 7705.37 |
| 0.50 | 7728.89 |
| 0.51 | 7728.89 |
| 0.52 | 7738.29 |
| 0.53 | 7763.38 |
| 0.54 | 7760.24 |
| 0.55 | 7758.67 |
| 0.56 | 7766.51 |
| 0.57 | 7766.51 |
| 0.58 | 7763.38 |
| 0.59 | 7763.38 |
| 0.60 | 7775.92 |
| 0.61 | 7786.89 |
| 0.62 | 7786.89 |
| 0.63 | 7785.33 |
| 0.64 | 7783.76 |
| 0.65 | 7794.73 |
| 0.66 | 7793.16 |
| 0.67 | 7805.71 |
| 0.68 | 7818.25 |
| 0.69 | 7818.25 |
| 0.70 | 7818.25 |
| 0.71 | 7843.33 |
| 0.72 | 7843.33 |
| 0.73 | 7843.33 |
| 0.74 | 7843.33 |
| 0.75 | 7841.76 |
| 0.76 | 7841.76 |
| 0.77 | 7840.20 |
| 0.78 | 7840.20 |
| 0.79 | 7840.20 |
| 0.80 | 7840.20 |
| 0.81 | 7840.20 |
| 0.82 | 7840.20 |
| 0.83 | 7852.74 |
| 0.84 | 7852.74 |
| 0.85 | 7852.74 |
| 0.86 | 7852.74 |
| 0.87 | 7852.74 |
| 0.88 | 7852.74 |
| 0.89 | 7851.17 |
| 0.90 | 7851.17 |
| 0.91 | 7851.17 |
| 0.92 | 7851.17 |
| 0.93 | 7851.17 |
| 0.94 | 7851.17 |
| 0.95 | 7851.17 |

Applying the fixed threshold to the test set (not retuned on test):

| Test threshold | Cost per 1,000 (INR) | Precision | Recall | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 7801.00 | 0.3333 | 0.0127 | 2231 | 4 | 155 | 2 |
| 0.10 | 6283.44 | 0.1729 | 0.5032 | 1857 | 378 | 78 | 79 |

The selected threshold and its training-OOF selection details are saved in [`models/cancel_threshold.json`](../models/cancel_threshold.json).

## SHAP explanation of the tree model

XGBoost is used for tree-based SHAP explanations (it is fitted for this task if another approach wins cross-validation). The SHAP TreeExplainer output is on the raw log-odds margin. For each reported order, base value plus the sum of all feature attributions was asserted equal to `predict(..., output_margin=True)` within 1e-4; maximum observed absolute error is **3.81e-06**.

Global mean absolute SHAP importance over test orders:

| Feature | Mean absolute SHAP (log-odds) |
| --- | --- |
| numeric__distance_km | 0.527085 |
| numeric__order_value_inr | 0.485024 |
| categorical__payment_mode_cod | 0.438787 |
| numeric__promo_used | 0.252254 |
| numeric__avg_prep_min | 0.144826 |

Three test orders with highest risk, nearest the median predicted risk, and lowest risk:

### Highest risk — order `111451`

Predicted cancellation probability: **0.9179**; base value: **0.082641**; raw margin: **2.414347**; reconstructed margin: **2.414347**; absolute additivity error: `4.77e-07`.

| Feature | SHAP contribution to log-odds |
| --- | --- |
| numeric__distance_km | +0.999209 |
| categorical__payment_mode_cod | +0.793021 |
| numeric__items | +0.155258 |

Risk-increasing signals include longer restaurant-to-customer distance, cash-on-delivery payment, and a larger basket; prioritize a proactive confirmation for this order.
### Near-median risk — order `111477`

Predicted cancellation probability: **0.2632**; base value: **0.082641**; raw margin: **-1.029634**; reconstructed margin: **-1.029634**; absolute additivity error: `2.38e-07`.

| Feature | SHAP contribution to log-odds |
| --- | --- |
| categorical__payment_mode_cod | +0.866812 |
| numeric__order_value_inr | -0.744869 |
| numeric__distance_km | -0.464149 |

This order has intermediate cancellation risk: cash-on-delivery payment increases the estimate, while higher order value and longer distance offset some of that risk in this model.
### Lowest risk — order `109550`

Predicted cancellation probability: **0.0064**; base value: **0.082641**; raw margin: **-5.043652**; reconstructed margin: **-5.043652**; absolute additivity error: `4.77e-07`.

| Feature | SHAP contribution to log-odds |
| --- | --- |
| numeric__order_value_inr | -1.640269 |
| numeric__distance_km | -0.895862 |
| numeric__avg_prep_min | -0.807736 |

Downward signals include higher order value, longer restaurant-to-customer distance, and a restaurant with longer average preparation time; they lower estimated cancellation odds, so routine handling is appropriate unless live context changes.

## Saved model

The selected cross-validated approach is **Logistic regression (default)**. Its fitted preprocessing-and-classifier pipeline is [`models/cancel_pipeline.joblib`](../models/cancel_pipeline.joblib), with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as its first step. The compressed file is **3,709 bytes (0.00 MiB)**; SHA-256: `a17120011d2efcc79ffea75a7ee19cebbe255d3a7fa64bd0a919975a5316c8ad`. It is under 25 MB: **True**.

Never load this joblib model from an untrusted source; pickle-based deserialization may execute code.
