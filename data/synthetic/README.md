# Simulated ventilation scenarios

Run `python3 scripts/simulate.py` from the repository root to create a local scenario directory. The default scenario uses assumed inputs.

- `timeseries.csv` contains one row per simulated interval and control strategy.
- `summary.json` records peak and final CO₂ concentration and cumulative outdoor air volume.
- `manifest.json` identifies synthetic data and records configuration, hashes, output checksums and model limits.

The simulator measures outdoor air volume in the scenarios. Energy consumption requires additional equipment measurements. [Scenario configuration](../../configs/scenarios/demo.json) · [Simulation program](../../scripts/simulate.py)
