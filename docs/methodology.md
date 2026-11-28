# Forecasting methodology

At each completed five-minute bin, ZB202 issues 288 forecasts for CO₂ (ppm), temperature (°C) and relative humidity (%) at five sensors. Three decisions determine the result: how to predict the first two hours, how to extend that trajectory to 24 hours and when an observed lab activity signal warrants a correction.

## Measurements and targets

The November 2 snapshot spans August 13 through November 2, 2026. Inputs can reuse an environmental reading for up to 15 minutes. A future target requires a measurement in its own five-minute bin. This distinction matters for AM308_01, which typically reports every ten minutes. Each candidate is scored on the same observed labels within its comparison. Pooled scores give more weight to sensors with more observations.

## The first two hours

| Target | Candidates | Selected approach before activity correction |
| --- | --- | --- |
| CO₂ | Persistence, NLinear, temporal convolutional network (TCN), mass balance, mass balance with learned residual | Use 48 history bins. Estimate an effective generation rate and air exchange rate from history, assume outdoor CO₂ of 420 ppm and integrate the balance. Freeze that model and learn a bounded additional source or sink for each forecast step. |
| Temperature | Persistence, ridge regression, Extra Trees, heat balance with and without residual forcing | Carry the current value forward. The physical alternatives estimate relaxation toward an effective thermal equilibrium. |
| Relative humidity | The same five families as temperature | Carry the current value forward. The moisture-balance alternatives predict humidity ratio and convert it back to relative humidity using their own predicted temperature and assumed pressure of 101.325 kPa. |

Thermal regression and tree candidates use each site's temperature and humidity at the origin and at lags of 5, 15, 30, 60, 120 and 240 minutes. Two-hour selection uses validation MAE at the final step. The balance parameters describe historical room operation. Predicting the effect of a new equipment setting requires synchronized actuator observations.

## Extending forecasts beyond two hours

Three extensions start from the same two-hour trajectory. One holds its endpoint. Another blends into the previous day's same-clock readings. The third fits direct ridge regressions at 3, 4, 6, 8, 12, 18 and 24 hours and interpolates between them. Validation MAE over steps 25–288 selects the extension per variable. CO₂ uses ridge, temperature uses the previous day, and humidity holds its endpoint. The ridge calendar features encode time of day and weekends. The lab can be used at any hour.

## Activity and announced visits

Only fresh occupancy and door reports enter event counts over 5, 15 and 30 minutes. A positive occupancy reading, positive magnet report or observed change of door state triggers a 30-minute activity window. An onset is the first trigger after six preceding bins without one. These are sensor signals; the records provide no verified headcounts.

An event-only ridge model learns corrections to the frozen near-term forecasts. Validation chooses zero, half or full strength separately for each variable. Only CO₂ uses a correction, at half strength. A new measurement updates the forecast at the next completed bin. A manually announced visit selects the forecast at arrival and can be rescheduled or cancelled. Its announcement supplies timing information only.

## Evaluation and uncertainty

The original two-hour backtest uses two consecutive 14-day blocks for model selection and evaluation. The day-ahead comparison uses 14 days for selection, seven for interval calibration and seven for evaluation. Each forecast and its full target window stay within the relevant evaluation block. The 90% pointwise interval uses a calibrated absolute-error radius for each sensor, target and horizon.

The activity study fits residuals on 14 days, selects their strength on four, calibrates on three and evaluates on the final seven. Its primary metric pools the first 24 leads after activity. Endpoint error and onset versus repeated-trigger results are reported separately. Overlapping origins share observations, and several experiments reuse the same snapshot. These retrospective results describe one room during the recorded period.

[Performance comparison](<../reports/2026-11-28 report.md>) · [Rolling and event inference instructions](day-forecasting.md) · [Two-hour rebuild instructions](room-forecasting.md)
