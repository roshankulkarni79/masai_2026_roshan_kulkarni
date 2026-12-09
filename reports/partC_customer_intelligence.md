# Part C Customer Intelligence

## Customer segmentation

The four behavioral features were standardized with `StandardScaler` before
fitting K-Means (`n_init=10`, `random_state=42`). WCSS is the K-Means
within-cluster sum of squared Euclidean distances in standardized space.
Dunn is computed directly from all point-pair Euclidean distances in that
space: the minimum distance between distinct clusters divided by the largest
within-cluster diameter.

| K | WCSS | Dunn index |
| ---: | ---: | ---: |
| 2 | 3587.0425 | 0.174048 |
| 3 | 900.6426 | 0.334182 |
| 4 | 811.7905 | 0.010842 |
| 5 | 741.7513 | 0.013770 |
| 6 | 702.1487 | 0.028165 |
| 7 | 667.2131 | 0.028165 |

The elbow is at K=3: WCSS drops sharply from 3587.04 to 900.64, while the
subsequent K=4 reduction is only 88.85 and later reductions are smaller.
K=3 is also supported by the largest Dunn index (0.334182); increasing to
K=4 sharply reduces separation relative to the largest cluster diameter.

### Segment profiles and actions

Means below are in original units (monthly orders, INR, or share from 0 to 1).
Segment numbers are the K-Means labels.

| Segment | Size | Business name | Monthly orders (mean) | Avg. order value INR (mean) | Promo share (mean) | Late-night share (mean) | Recommended action |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | 338 | Night-owl premium diners | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Offer a late-night premium bundle and align staffing to the segment's high after-hours share. |
| 1 | 842 | Occasional value seekers | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Test a weekday value-meal reactivation offer, measuring repeat orders before broadening it. |
| 2 | 620 | Promo-powered regulars | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Replace blanket discounts with targeted, capped offers to retain order frequency while limiting promo cost. |

### PCA

PCA was fit to the four standardized features. Its explained-variance ratios
are 0.53410529, 0.40457350, 0.03369914, and 0.02762207 (sum = 1.00000000).
Three components are needed to retain at least 95% of variance (cumulative
variance = 0.97237793).

| Segment | PC1 centroid coordinate | PC2 centroid coordinate |
| ---: | ---: | ---: |
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

PCA maximizes global linear variance, not segment separation, so low-variance
components can still contain behavior that distinguishes customers. A
two-dimensional projection omits 6.13% of the variance and may conceal
nonlinear structure.

## Anomaly detection

All 11,960 cleaned orders from `train.csv` and `test.csv` were combined. The
numeric inputs were median-imputed on this combined set for Isolation Forest.
The z-score is calculated over all cleaned orders and flags
`abs(z) > 3`; the IQR method uses the combined-set 1.5-IQR fences
(`[-583.5, 2052.5]`). Isolation Forest uses the five requested features,
`contamination=0.01`, and `random_state=42`. Truth labels are the 120 order IDs
in `anomaly_truth.csv`.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Z-score, `order_value_inr` | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR, `order_value_inr` | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest, 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Isolation Forest sensitivity and deployment

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would deploy the z-score rule for this dataset: it has the best observed
precision, recall, and F1, flagging all 120 truth cases and no others. A
z-score can fail when strong skew makes the mean and standard deviation poor
descriptions of the main population, or when numerous extremes inflate them
enough to mask anomalies. Skewness of cleaned `order_value_inr` is 10.4566
(sample skewness, same cleaned-order population as Part A), so strong skew is
present; however, consequential masking is not evident in this run because
the z-score still detects all truth cases. The Part A audit report did not
include a numeric skewness value; it is calculated here from the cleaned
orders for this comparison.

## Item-based collaborative filtering

`interactions.csv` has 19,694 observed ratings from 2,996 users and 80
restaurants. Matrix sparsity is **91.7832%**, calculated as
`1 - 19,694 / (2,996 × 80)`.

Ratings were randomly split 80/20 by row with seed 42. For the test metrics,
user means and item-item cosine similarities were fit using training ratings
only. Similarity is computed on mean-centred restaurant columns in the
user-by-restaurant matrix, with unrated cells set to zero. A prediction uses
the user's positively similar rated restaurants only, keeps at most the 10
largest similarities (ties by smaller `restaurant_id`), and divides the
similarity-weighted centred ratings by the sum of absolute similarities.
With no positive-similarity neighbor it falls back to the user's training
mean; a user without a training rating falls back to the global training
mean. The global-mean baseline always predicts the training global mean.

| Test predictor | RMSE |
| --- | ---: |
| Global training mean | 1.1751 |
| Item-based | 1.0055 |

The item-based predictor is lower by about 0.1697 RMSE. With 91.7832% of
matrix cells unrated, most user-restaurant pairs have no direct rating; item
similarity lets the model use a user's observed ratings to estimate some of
those missing preferences.

For recommendations, the similarities and user means were refit on all
ratings. Restaurants already rated by that user anywhere in
`interactions.csv` were excluded. Predictions are ordered by value rounded
to six decimals, then by ascending restaurant ID.

| User | Top 5 restaurant IDs (predicted rating) |
| ---: | --- |
| 1 | 71 (2.469076), 58 (2.343936), 56 (2.288605), 46 (2.282392), 6 (2.278685) |
| 2 | 42 (4.781524), 68 (4.723649), 10 (4.698831), 8 (4.680101), 59 (4.644614) |
| 3 | 1 (4.000000), 11 (4.000000), 12 (4.000000), 13 (4.000000), 14 (4.000000) |

In the repository's actual `interactions.csv`, user 3's ratings are 2, 4, and
2, so the all-ratings mean is 2.6667, not 4.0. The five predictions above
are 4.0 under the specified positive-neighbor formula; their matching the
provided restaurant-ID reference does not make 4.0 user 3's mean.
