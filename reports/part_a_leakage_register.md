# Part A Leakage Register

| Column | Risk | Decision |
| --- | --- | --- |
| delivery_time_min | ETA target | Never use as feature |
| cancelled | Cancellation target | Never use as feature |
| refund_issued | Happens after cancellation | Exclude |
| order_id | Identifier only | Exclude |
| customer_id | Can memorise users | Exclude or aggregate |
| restaurant_id | Can memorise restaurants | Exclude or aggregate |
