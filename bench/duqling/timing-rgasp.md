# Same-machine fit time: rgasp (RobustGaSP 0.6.8) vs rlibkriging

Produced by `timing_rgasp.R` (raw rows in `timing/`). Same data sets as the benchmark (duqling seeds, replication 1), 4-core container, reference BLAS.
`rgasp`: the paper's fit (`nugget.est = TRUE`, 2 starts, single-threaded). `lk4`: `Kriging(..., noise = "nugget")`, `optim = "BFGS4"` (4 starts) on 4 threads; `lk1`: the same on 1 thread (`parallel_set_num_threads_percent`), identical fitted models.

| function | d | n | NSR | rgasp (s) | lk4 (s) | lk1 (s) | rgasp/lk4 | rgasp/lk1 | FVU rgasp | FVU libKriging |
|---|---|---|---|---|---|---|---|---|---|---|
| forrester1 | 1 | 500 | 0 | 6.9 | 2.7 | 9.6 | 2.6 | 0.7 | 1.56e-14 | 5.33e-14 |
| banana | 2 | 500 | 0 | 12.0 | 7.2 | 9.1 | 1.7 | 1.3 | 4.98e-11 | 3.42e-10 |
| ishigami | 3 | 500 | 0 | 14.6 | 1.7 | 4.3 | 8.8 | 3.4 | 3.40e-05 | 3.44e-05 |
| park4 | 4 | 500 | 0 | 16.2 | 2.6 | 6.4 | 6.2 | 2.5 | 8.44e-08 | 8.47e-08 |
| friedman | 5 | 500 | 0 | 28.1 | 2.0 | 4.6 | 14.2 | 6.1 | 1.51e-07 | 2.76e-07 |
| circuit | 6 | 500 | 0 | 30.9 | 1.7 | 4.2 | 18.0 | 7.3 | 8.01e-08 | 1.40e-07 |
| piston | 7 | 500 | 0 | 42.1 | 1.6 | 4.5 | 26.9 | 9.4 | 1.44e-04 | 1.52e-04 |
| borehole | 8 | 500 | 0 | 27.9 | 1.5 | 3.5 | 18.7 | 8.0 | 8.28e-07 | 1.16e-06 |
| wingweight | 10 | 500 | 0 | 52.3 | 2.0 | 4.8 | 26.0 | 10.8 | 4.72e-07 | 2.02e-06 |
| oo15 | 15 | 500 | 0 | 67.4 | 3.2 | 9.4 | 21.1 | 7.2 | 3.69e-05 | 6.84e-04 |
| friedman20 | 20 | 500 | 0 | 118.2 | 4.3 | 8.1 | 27.6 | 14.6 | 2.21e-06 | 2.11e-04 |
| onehundred | 100 | 500 | 0 | 635.0 | 6.0 | 18.5 | 105.2 | 34.4 | 2.08e-01 | 8.09e-01 |
| forrester1 | 1 | 500 | 0.1 | 5.2 | 1.1 | 2.2 | 4.9 | 2.3 | 2.58e-03 | 2.57e-03 |
| banana | 2 | 500 | 0.1 | 9.3 | 1.3 | 3.5 | 7.0 | 2.7 | 3.46e-03 | 3.37e-03 |
| ishigami | 3 | 500 | 0.1 | 12.4 | 1.6 | 3.6 | 7.8 | 3.4 | 2.49e-02 | 2.52e-02 |
| park4 | 4 | 500 | 0.1 | 13.6 | 1.3 | 3.1 | 10.4 | 4.4 | 2.49e-03 | 2.61e-03 |
| friedman | 5 | 500 | 0.1 | 19.7 | 1.4 | 3.4 | 14.6 | 5.8 | 5.89e-03 | 6.24e-03 |
| circuit | 6 | 500 | 0.1 | 21.5 | 1.4 | 3.6 | 15.8 | 6.0 | 4.00e-03 | 4.15e-03 |
| piston | 7 | 500 | 0.1 | 29.1 | 2.2 | 5.1 | 13.2 | 5.7 | 9.40e-03 | 9.78e-03 |
| borehole | 8 | 500 | 0.1 | 28.4 | 2.0 | 4.9 | 14.1 | 5.8 | 3.67e-03 | 4.07e-03 |
| wingweight | 10 | 500 | 0.1 | 40.5 | 2.2 | 5.5 | 18.8 | 7.4 | 5.54e-03 | 6.50e-03 |
| oo15 | 15 | 500 | 0.1 | 36.7 | 2.0 | 5.9 | 18.1 | 6.3 | 4.21e-02 | 4.83e-02 |
| friedman20 | 20 | 500 | 0.1 | 65.5 | 3.4 | 8.6 | 19.3 | 7.6 | 9.45e-03 | 1.53e-02 |
| onehundred | 100 | 500 | 0.1 | 509.8 | 6.2 | 19.0 | 82.6 | 26.8 | 1.93e-01 | 7.67e-01 |
| ishigami | 3 | 1000 | 0 | 126.3 | 25.1 | 58.2 | 5.0 | 2.2 | 4.86e-07 | 8.52e-07 |
| borehole | 8 | 1000 | 0 | 278.2 | 11.1 | 25.5 | 25.0 | 10.9 | 9.28e-08 | 1.35e-07 |
| wingweight | 10 | 1000 | 0 | 430.4 | 14.4 | 36.7 | 29.9 | 11.7 | 4.29e-08 | 1.76e-07 |
| friedman20 | 20 | 1000 | 0 | 946.2 | 17.9 | 50.4 | 53.0 | 18.8 | 3.45e-07 | 4.66e-05 |

n = 500: geometric mean of rgasp/lk4 = 14.0 (range 1.7 to 105.2), of rgasp/lk1 = 5.6 (range 0.7 to 34.4).

n = 1000: geometric mean of rgasp/lk4 = 21.1 (range 5.0 to 53.0), of rgasp/lk1 = 8.5 (range 2.2 to 18.8).

## Accuracy gap at NSR = 0, high d (diagnostic, a posteriori)

With the default `LK_THETA_UPPER_FACTOR = 10`, many range parameters sit at
their upper bound when inputs are inactive (`friedman20`: 15 of 20). rgasp's
bounds are much wider (about 5500 here). One fit per function, n = 500, NSR = 0:

| function | FVU rgasp | FVU libKriging, factor 10 | FVU libKriging, factor 1000 |
|---|---|---|---|
| wingweight | 4.7e-07 | 2.0e-06 | 5.8e-07 |
| oo15 | 3.7e-05 | 6.8e-04 | 7.0e-03 |
| friedman20 | 2.2e-06 | 2.1e-04 | 2.9e-06 |
| onehundred | 2.1e-01 | 8.1e-01 | 8.1e-01 |

The bound explains the gap on `friedman20` and `wingweight`, not on `oo15`
(worse with the wider bound) nor `onehundred`. Found after looking at the
results: any benchmark variant using it is tuned, and must be reported as such.
