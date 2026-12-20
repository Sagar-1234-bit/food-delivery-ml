# Part A Data Quality Report

- Rows removed: 400
- Duplicate order ids in raw: 400
- City names standardised, Bangalore renamed to Bengaluru.
- Weather and payment placeholders converted to missing.
- INR text removed from order value.
- Impossible times removed.
# Part A EDA Report

- Raw rows: 12400
- Cleaned rows: 12000
- Train rows: 9600
- Test rows: 2400
- Cancellation rate: 0.0653

## Missing Values

order_id                0
customer_id             0
restaurant_id           0
order_ts             9600
city                    0
items                   0
order_value_inr         0
distance_km           480
prep_time_min         360
rider_load            360
weather               240
payment_mode            0
promo_used              0
delivery_time_min       0
cancelled               0
refund_issued           0

## City Counts

city
Mumbai       2652
Pune         2443
Bengaluru    2416
Delhi        2319
Hyderabad    2170

## Numeric Summary

                     count                        mean                  min                  25%                  50%                  75%                  max          std
order_id           12000.0                    106000.5             100001.0            103000.75             106000.5            109000.25             112000.0   3464.24595
customer_id        12000.0                  899.273833                  1.0                454.0                903.0               1344.0               1800.0   516.708916
restaurant_id      12000.0                  119.801417                  1.0                 60.0                120.0                180.0                240.0    69.522792
order_ts              2400  2026-03-02 01:08:25.625000  2026-01-01 12:00:00  2026-01-29 19:29:15  2026-03-01 23:04:00  2026-04-01 16:43:15  2026-04-30 21:44:00          NaN
items              12000.0                    3.777333                  0.0                  2.0                  4.0                  5.0                 39.0     3.305147
order_value_inr    12000.0                 1018.378583                 60.0               405.75                710.0               1064.0              39937.0  2717.089527
distance_km        11520.0                    4.165448                 -1.0                 2.12                 3.55                 5.56                 18.0     2.779599
prep_time_min      11640.0                   18.205919                  4.0               13.975                 18.2                 22.3                 40.4     6.036186
rider_load         11640.0                    1.990034                  0.0                  1.0                  2.0                  3.0                  9.0     1.426338
promo_used         12000.0                     0.29875                  0.0                  0.0                  0.0                  1.0                  1.0     0.457729
delivery_time_min  12000.0                    53.86875                 15.2                 43.7                 52.0                 62.3                146.0    14.594023
cancelled          12000.0                    0.065333                  0.0                  0.0                  0.0                  0.0                  1.0     0.247123
refund_issued      12000.0                     0.07575                  0.0                  0.0                  0.0                  0.0                  1.0     0.264609
# Part A Leakage Register

| Column | Risk | Decision |
| --- | --- | --- |
| delivery_time_min | ETA target | Never use as feature |
| cancelled | Cancellation target | Never use as feature |
| refund_issued | Happens after cancellation | Exclude |
| order_id | Identifier only | Exclude |
| customer_id | Can memorise users | Exclude or aggregate |
| restaurant_id | Can memorise restaurants | Exclude or aggregate |
