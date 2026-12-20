# Part E - Responsible AI / Fairness Check

Total orders: 12000, overall cancel rate: 0.0653

## City

| city      |   orders |   cancel_rate |   refund_rate |   avg_delivery |
|:----------|---------:|--------------:|--------------:|---------------:|
| Bengaluru |     2416 |        0.065  |        0.0762 |        54.0244 |
| Delhi     |     2319 |        0.0569 |        0.0651 |        53.6069 |
| Hyderabad |     2170 |        0.0631 |        0.0747 |        53.4121 |
| Mumbai    |     2652 |        0.0739 |        0.0826 |        54.004  |
| Pune      |     2443 |        0.0663 |        0.079  |        54.2222 |

Cancel rate disparity ratio (max/min): 1.30
Flag: disparity above 1.25, this group needs monitoring.

## Payment mode

| payment_mode   |   orders |   cancel_rate |   refund_rate |   avg_delivery |
|:---------------|---------:|--------------:|--------------:|---------------:|
| card           |     2413 |        0.0493 |        0.0634 |        53.6143 |
| cod            |     2310 |        0.1346 |        0.1416 |        53.713  |
| upi            |     6144 |        0.05   |        0.0596 |        53.9689 |
| wallet         |     1133 |        0.0415 |        0.0556 |        54.1848 |

Cancel rate disparity ratio (max/min): 3.24
Flag: disparity above 1.25, this group needs monitoring.

## Promo used

|   promo_used |   orders |   cancel_rate |   refund_rate |   avg_delivery |
|-------------:|---------:|--------------:|--------------:|---------------:|
|            0 |     8415 |        0.0752 |        0.0853 |        53.9511 |
|            1 |     3585 |        0.0421 |        0.0533 |        53.6754 |

Cancel rate disparity ratio (max/min): 1.79
Flag: disparity above 1.25, this group needs monitoring.

## Conclusion
No customer group should be treated worse by the model. City and payment mode are checked because a model can quietly learn to penalise one group. Any group crossing the 1.25 disparity flag will be reviewed before deployment.