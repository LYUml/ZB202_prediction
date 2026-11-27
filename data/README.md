# Data sources

| Location | Contents |
| --- | --- |
| [IoT snapshots](raw/zb202_iot/) | Original InfluxDB annotated CSV exports with independent counts, metadata and SHA-256 hashes |
| [Public data](raw/public/) | Original UCI occupancy dataset archives and attribution manifests under CC BY 4.0 |
| [Reference files](raw/reference/) | Three IFC files and an AHU screenshot with an unknown observation time |
| [Processed observations](processed/zb202_iot/README.md) | Causally aligned observations on a five-minute grid |
| [Synthetic runs](synthetic/README.md) | Ventilation scenario outputs from the simulator |

The [November 2 snapshot](raw/zb202_iot/2026-11-02T13-25-47.919Z/manifest.json) contains 1,240,019 field observations spanning August 13 through November 2, 2026. Each CSV row holds one field value. Repeated headers identify separate tables. The export covers records retained by the server at the requested cutoff.

Each snapshot includes the original compressed CSV, a source manifest, independent server counts, the earliest record and a field summary. The [inspection script](../scripts/validation/inspect-export.py) reads the annotated format. The two public datasets support external CO₂ comparisons using their measured concentrations.

## Export and verify a snapshot

Use Node.js 20 or later. Install dependencies with `npm ci --prefix influxdb` and set the connection details using [the environment template](../influxdb/.env.example). From the repository root, run `npm --prefix influxdb run data:export`, then `npm --prefix influxdb run data:verify -- data/raw/zb202_iot/<snapshot>` using the directory created by the export.
