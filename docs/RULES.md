# Computational rules

* **Days.** Day numbers count from 1 January 2010. An acquisition day of 1–3 in the composite that starts on day 353
  belongs to the next year. A record whose acquisition day lies outside its period is unusable.
* **Quality.** Class 0: pixel reliability 0. Class 1: reliability 1, no adjacent cloud, usefulness index at most 7.
  Unusable: all other records and any record with mixed clouds, snow or ice, shadow, or NDVI outside [−0.2, 1].
* **Composites.** The latest reprocessing is used when the catalog holds several files for one period. Missing
  composites are missing observations.
* **Issue days.** *T* is the day before the nominal start of a composite. A composite is available if its last day
  plus 8 days is not later than *T*. Observations older than *H* days are not used.
* **Seasonal level.** Ridge regression on the good observations of 2010–2018, without penalty on the constant. For the
  proposed model, *K* and λ are part of the parameter search; the seasonal-profile baseline takes the pair with the
  smallest error in 2016–2018 after a fit to 2010–2015.
* **Residual scale.** Standard deviation of the good training residuals (at least 0.003); the common scale is its
  median over pixels. A third option, the 0.9 quantile of changes within 48 days, was also in the search.
* **Parameter selection.** 184 random combinations for each of 8 seasonal settings (duplicates removed), then a
  coordinate search from the best five, which also multiplies *a* and ε0 by a common factor of 0.80–1.20. Only
  2019–2021 is used.
* **Persistence interval.** Symmetric, with the 0.9 conformal quantile of the calibration errors for each window; the
  scale (common or by pixel) with the smaller calibration width is used. The other baselines are calibrated for each
  window in the same way.
* **Comparison.** Table 1 uses the good targets for which the proposed model gives an interval. The issue rates of the
  refusal rule use all good targets.
* **Bootstrap.** 2,000 samples of blocks (0.5° cell × calendar year), seed 20261223, percentile intervals.
* **Example pixel of Figure 1.** The 0.75 quantile of the 0.95 NDVI quantile among the fifth of the pixels with the
  most targets. The rule does not use forecast errors.
