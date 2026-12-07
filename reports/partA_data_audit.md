# Part A Data Audit

Cleaned row count: 11,960.

Counts recorded after each `clean_orders` step.

| Cleaning step | Rows | Missing cells (`distance_km`, `prep_time_min`, `rider_load`, `weather`) |
| --- | ---: | ---: |
| Remove exact duplicate rows | 12000 | 1200 |
| Standardize strings | 12000 | 1440 |
| Correct data types | 12000 | 1440 |
| Remove impossible values | 11960 | 1437 |
