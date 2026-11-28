# Twenty-four-hour rolling room forecasts

Each completed five-minute bin can start a new 288-step forecast at five sites. The JSON contains a UTC origin, lead times in minutes and three arrays per available site and variable: the point forecast, lower bound and upper bound. CO₂ is in ppm, temperature in °C and relative humidity in percentage points. A null variable indicates insufficient history.

## Run or rebuild

From the repository root, with the November snapshot and the day model available locally:

```sh
.venv/bin/python scripts/forecast_day.py > /tmp/zb202-day.json
```

To rebuild, first follow the [two-hour rebuild guide](room-forecasting.md) including the verification steps. Supply those run directories so the new model can copy the frozen CO₂ checkpoint and compare predictions with the original test archives. The near-term adapter uses the previously verified persistence winners for temperature and humidity.

```sh
day=artifacts/forecasting/day-rebuild
.venv/bin/python scripts/experiments/day_forecast.py "$day" --co2 "$co2" --climate "$thermal"
.venv/bin/python scripts/validation/verify_day.py "$day"
.venv/bin/python scripts/forecast_day.py --run "$day" > "$day/example.json"
```

## Update from observations

Start the command with `--stream`. It initializes from the latest completed bin in the processed snapshot, writes the initial forecast, then reads one JSON object per line on standard input. Each subsequent forecast is flushed as one line on standard output. A collector can pipe finalized bins into this process. Use `--processed` to select a snapshot or `--origin` to start a historical replay at a particular completed bin. A Python caller can use [RollingRoom.prime, update and predict](../src/zb202/forecasting/day.py) directly.

For example, this message advances the default November 2 snapshot by five minutes and supplies a CO₂ observation for one sensor. The enclosing bin ends at 13:30 UTC. Send all available observations for that bin in the same message.

```json
{"bin_end_unix_utc":1793626200,"observations":{"AM103_05/co2_ppm":{"value":450,"event_unix_utc":1793626180}}}
```

Names are formed from the site and field, separated by a slash. The supported fields are `co2_ppm`, `temperature_c` and `relative_humidity_pct`. Each reading must belong to the five-minute interval ending at the supplied Unix timestamp. Missing entries age out after 15 minutes. Skipped bins advance the clock. Duplicate or older bins are rejected. Send only finalized bins. The command has no live building-system connector.

## Selection and intervals

All candidates share the verified first 24 predictions. For steps 25–288, compare holding the two-hour endpoint, blending into the preceding day's same-clock observations over one hour, and direct ridge regression at 3, 4, 6, 8, 12, 18 and 24 hours with interpolation between knots. Ridge uses lagged observations, their availability and calendar features. A missing previous-day value falls back to the two-hour endpoint.

Fit regression on the earliest segment, select one extension per variable on the next 14 days using pooled observed-label MAE beyond two hours, then freeze the selection. The next seven days calibrate an absolute-error radius separately for each candidate, site, field and horizon at nominal 90% coverage. The final seven days evaluate point error, interval width and actual coverage. Only origins with the full 24-hour target window inside their split enter evaluation. Only measured future labels count. The resulting coverage describes individual pointwise intervals. Serial dependence, previously studied dates and changes in room operation limit extrapolation to future periods.

The run directory contains validation rankings and all 288 test-horizon metrics in `metrics.json`, per-site and per-candidate metrics in `site-metrics.json`, and selected test predictions, measured labels, origin timestamps and interval radii in five site archives. The verification program recomputes all selected-model horizon scores and compares twelve sequential updates with forecasts from the recorded history.

## Lab use at irregular times

To inspect the forecast for a visit two hours after the latest completed sensor bin, run:

```sh
.venv/bin/python scripts/forecast_day.py --use-in-minutes 120
```

The optional `lab_uses` output lists the announced start, remaining minutes, optional end and the five-site baseline forecast at arrival (point and interval for each variable). It rounds an off-grid arrival up to the next five-minute forecast time and records that timestamp. Upcoming visits outside 24 hours stay listed until they enter the prediction horizon. A known end keeps an ongoing visit listed after its start. A visit with unknown duration supplies only an arrival deadline. An empty list means no use was announced. Any clock time and day of the week are valid.

Pass a JSON array with `--lab-uses path.json`, or send a message on the stream:
```json
{"lab_uses":[{"id":"experiment-17","known_at":"2026-11-02T13:25:00Z","in_minutes":120}]}
```
A later notice with the same ID replaces the previous start and end. Use `start` with an explicit UTC offset instead of `in_minutes` for an absolute start. An optional `end` also needs an offset. To cancel, send the ID, new `known_at` and `"cancelled":true`. Notices become visible at the first forecast origin at or after their knowledge time. The countdown is anchored to the original notice. Keep the notice history in the input file to replay it after a restart.

The stream also accepts occupancy and magnet event fields from the snapshot schema. The output lists each sensor's most recent report within 30 minutes and its age. Missing reports leave activity unknown. These observations provide context alongside the forecast. The notice selects a forecast deadline. Estimating the effects of the visit itself requires measured visit outcomes.

## Activity after occupancy or door signals

The default November day run loads the validated event model. Use `--baseline` to replay the original forecast, or `--activity-model PATH` to attach a rebuilt correction to its matching day run. For a clean rebuild after training the day model, run:

```sh
.venv/bin/python scripts/experiments/activity_forecast.py artifacts/forecasting/activity-rebuild --day "$day"
.venv/bin/python scripts/forecast_day.py --run "$day" --activity-model artifacts/forecasting/activity-rebuild/activity.joblib
```

The correction counts newly reported occupancy and door values in the last 5, 15 and 30 minutes. Positive occupancy, a positive magnet report or a fresh door transition from a known previous value triggers a 30-minute window. The first such bin after six preceding bins without a trigger is an onset. These signals indicate possible activity. Reports do not establish headcount or an arrival time. The features use no work schedule. Send readings in their actual observation bins through the existing stream interface.

The experiment fits regularized residuals on 14 days, selects zero, half or full strength per field on four later days, calibrates active intervals on the next three days and evaluates on the final seven days of the previously studied snapshot. Selection targets pooled MAE over the first 24 leads on recently active origins. The chosen correction applies to CO₂ at half strength. Temperature and humidity retain their baseline predictions and intervals. After two hours all three return to their original forecast trajectory. Each issued forecast lists its adjusted fields, and the arrival-time lookup uses the resulting predictions. Run artifacts include paired observations, point forecasts, onset flags, all-window and endpoint MAE, and empirical interval coverage.
