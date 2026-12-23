# Computational rules

* **Days.** Day numbers count from 1 January 2010. An acquisition day of 1–3 in the composite that starts on day 353
  belongs to the next year. A record whose acquisition day lies outside its period is unusable.
* **Quality.** Class 0: pixel reliability 0. Class 1: reliability 1, no adjacent cloud, usefulness index at most 7.
  Unusable: all other records and any record with mixed clouds, snow or ice, shadow, or NDVI outside [−0.2, 1].
* **Composites.** Of several files for one period, the version is chosen by the rule in the next item. Missing
  composites are missing observations.
* **Versions.** The production time in a file name (UTC day) decides whether a file existed on a given day. Fitting and
  calibration use the newest version of every file produced by the first test issue day, 31 December 2021; a
  calibration target produced later (period of 19 December 2021, window 2) is not used. At a test issue day *T*, the
  newest version produced by *T* is used, or the composite is left out (`Study.use_versions`, `Study.at`). In the 48-day
  history of the selected model this concerns the composites of 6 March 2022 (one issue day), 16 November 2024 (two)
  and 23 April 2025 (one, left out). The composite of 13 August 2021 was reprocessed in April 2026; its first version
  is used before that. Test targets come from the latest versions. `evaluation.json`, entry `versions`, lists the
  issue days and gives the results of the proposed model without the rule at the test issue days.
* **Issue days.** *T* is the day before the nominal start of a composite. A composite is available if its last day
  plus 8 days is not later than *T*. Observations older than *H* days are not used.
* **Seasonal level.** Ridge regression on the good observations of 2010–2018, without penalty on the constant. For the
  proposed model, *K* and λ are part of the parameter search; the seasonal-profile baseline takes the pair with the
  smallest error in 2016–2018 after a fit to 2010–2015.
* **Residual scale.** Standard deviation of the good training residuals (at least 0.003); the common scale is its
  median over pixels. A third option, the 0.9 quantile of changes within 48 days, was also in the search.
* **Parameter selection.** 187 random combinations for each of 8 seasonal settings (duplicates removed), then a
  coordinate search from the best five, which also multiplies *a* and ε0 by a common factor of 0.80–1.20. Only
  2019–2021 is used.
* **History of the baselines.** Persistence and boosting search the 23 latest available composites; the Kalman filter
  uses 365 days; the proposed model uses *H* days.
* **Order of observations.** The periods of days 353 and 1 overlap, but no usable observation of the studied pixels is
  older than one of an earlier composite (`tests/test_information_set.py`), so file order equals time order.
* **Issue days of the test.** 113 composite starts are scheduled from 1 January 2022 to 17 November 2026; a start gives an
  issue day if the file of at least one of the two windows exists (106). `horizon_all_starts` in `evaluation.json` gives
  the admissible horizon for all 113; the seven additional days have no targets, so no error can be computed.
* **Last composite.** Terra MODIS stopped collecting science data on 1 December 2026, one day before the end of the period
  that began on 17 November. `without_last_composite` in `evaluation.json` gives Table 1 without this composite as a target.
* **Interval centers at an equal share.** For every method except persistence (one width per window), the forecasts with the
  narrowest intervals are taken until their number equals that of the proposed model at a tolerance of 0.05.
  Widths are rounded to 12 decimals before sorting, so that ties do not depend on the library version.
* **Minimum share of intervals.** `issue_share.csv` repeats the choice (11) among the evaluated combinations with at least
  0, 85 or 90 % of the calibration cases with an interval; it is a sensitivity check and not used elsewhere.
* **Persistence interval.** Symmetric, with the 0.9 conformal quantile of the calibration errors for each window; the
  scale (common or by pixel) with the smaller calibration width is used. The other baselines are calibrated for each
  window in the same way.
* **Comparison.** Table 1 uses the good targets for which the proposed model gives an interval and a persistence
  forecast exists. The issue rates of the refusal rule use all good targets with a persistence forecast; those of
  `issue_share.csv` use all good targets.
* **Variants.** Table 2 compares each variant with the full model on the cases for which both give an interval
  (`ablation.csv`, columns `full_*`; paired differences with 95 % intervals in `evaluation.json`, `ablation_difference`).
  The delay-free variant keeps the version rule for composites that ended at least 8 days before *T*; it is
  hypothetical, because the composite that ends on *T* cannot have been produced by then: on 97 of the 106 test issue
  days it uses a file produced later (`delay_0_later_files`). The variant with a constant residual sets *a* = 0 and the
  initial slope to zero (ν = 10¹²); all other parameters are selected again by (11) (`theta_constant.json`), which
  also changes λ and the error bounds, or kept unchanged (setting `same theta`), which isolates the effect of the slope.
* **Bootstrap.** 2,000 samples of blocks (0.5° cell × calendar year), seed 20261223, percentile intervals.
* **Example pixel of Figure 2(b).** The 0.75 quantile of the 0.95 NDVI quantile among the fifth of the pixels with the
  most targets. The rule does not use forecast errors.
