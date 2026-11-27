# Processed IoT observations

The [preparation command](../../../docs/room-forecasting.md#rebuild-from-a-checkout) writes each snapshot to a pipeline directory named with its version and content hash.

- `aligned.npz` contains UTC five-minute timestamps, historical readings, their ages and observed CO₂ targets.
- `manifest.json` records fields, input and code hashes, configuration, coverage and gaps.

Inputs can reuse past readings within a configured age limit. A target requires an observation in its own time bin. Occupancy and door events record the latest event; persistent room occupancy and headcounts require additional information. Source timestamps describe the event time. Training code handles chronological splits and fits normalization on the training period.
