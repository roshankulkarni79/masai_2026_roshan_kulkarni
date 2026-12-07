# Part A Hypothesis Tests

All tests use the 9,568-row imputed training set (`data/train_imputed.csv`) and
a significance level of \(\alpha = 0.05\). The clear and rain samples contain
500 rows each, selected with `random_state=42`.

## Delivery-time normality and weather comparison

The Shapiro-Wilk null hypothesis is that the sampled delivery times come from
a normal distribution.

| Weather | H0 | H1 | Shapiro-Wilk W | p-value | Decision at \(\alpha=0.05\) |
| --- | --- | --- | ---: | ---: | --- |
| Clear | Delivery times are normally distributed. | Delivery times are not normally distributed. | 0.968205 | 6.1082e-09 | Reject H0; normality is not supported for clear-weather deliveries. |
| Rain | Delivery times are normally distributed. | Delivery times are not normally distributed. | 0.960721 | 2.7382e-10 | Reject H0; normality is not supported for rainy-weather deliveries. |

Because both samples reject normality, the weather groups were compared with a
two-sided Mann-Whitney U test rather than an independent-samples t-test.

- **H0:** Clear- and rain-weather delivery-time distributions are the same.
- **H1:** The delivery-time distributions differ between clear and rain.
- **Test statistic:** \(U = 97{,}990.5\)
- **p-value:** \(3.3297 \times 10^{-9}\)
- **Significance level:** \(\alpha = 0.05\)
- **Decision:** Reject H0. In this training sample, delivery times differ by
  weather; rain has a higher observed mean (57.83 min vs. 52.42 min) and median
  (55.30 min vs. 50.15 min), consistent with longer deliveries in rain.

The Mann-Whitney test compares ranks/distributions, not means directly; the
group means above are descriptive.

## Delivery-time comparison across cities

Since the normality checks above argue against ANOVA, the five city groups were
compared with the Kruskal-Wallis test.

- **H0:** Delivery-time distributions are the same across all five cities.
- **H1:** At least one city's delivery-time distribution differs.
- **Test statistic:** \(H(4) = 4.3821\)
- **p-value:** \(0.3568\)
- **Significance level:** \(\alpha = 0.05\)
- **Decision:** Fail to reject H0. There is not sufficient evidence in this
  training sample that delivery-time distributions differ by city; this does
  not establish that the cities are identical.

Kruskal-Wallis tests ranks/distributions rather than equality of means. The
observed city means (minutes) were Bengaluru 54.10, Delhi 53.69, Hyderabad
53.37, Mumbai 53.87, and Pune 54.21.

## Payment mode and cancellation

The chi-square test of independence uses the following observed counts:

| Payment mode | Not cancelled (0) | Cancelled (1) |
| --- | ---: | ---: |
| Card | 1,835 | 89 |
| COD | 1,615 | 261 |
| UPI | 4,638 | 238 |
| Wallet | 854 | 38 |

Expected counts under independence:

| Payment mode | Not cancelled (0) | Cancelled (1) |
| --- | ---: | ---: |
| Card | 1,798.120 | 125.880 |
| COD | 1,753.260 | 122.740 |
| UPI | 4,556.981 | 319.019 |
| Wallet | 833.640 | 58.360 |

- **H0:** `payment_mode` and `cancelled` are independent.
- **H1:** `payment_mode` and `cancelled` are associated.
- **Test statistic:** \(\chi^2(3) = 207.8241\)
- **p-value:** \(8.5988 \times 10^{-45}\)
- **Significance level:** \(\alpha = 0.05\)
- **Decision:** Reject H0. Cancellation rates are associated with payment
  mode in this training sample, which may help identify groups for further
  investigation.

This association does not establish that payment mode causes cancellation:
the data are observational, and other factors may influence both.

## 95% confidence interval for mean delivery time

Using \(n=9{,}568\), \(\bar{x}=53.8566\) minutes, and sample standard deviation
\(s=14.5490\) minutes:

\[
\bar{x} \pm 1.96\frac{s}{\sqrt{n}}
= 53.8566 \pm 0.2915
= [53.5651,\ 54.1481]\text{ minutes}.
\]

In repeated samples, 95% of intervals constructed this way would contain the
population mean delivery time; this does not mean there is a 95% probability
that this particular interval contains the fixed population mean.

For the clear-versus-rain comparison, a **Type I error** would be concluding
that weather groups differ when their delivery-time distributions are actually
the same; a **Type II error** would be failing to detect a real difference
between those distributions.
