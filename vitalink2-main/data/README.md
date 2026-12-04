# VitaLink v2 Data Directory

- `raw/`: Raw downloaded datasets or manual hospital survey tables (synthetic/public only; **never store real patient data**).
- `processed/`: Processed simulation outputs and SQLite event logs (`events.db`).
- `cached/`: Cached OpenStreetMap road graphs (`.graphml`). Nothing in the codebase creates this file automatically. To use real Silchar roads, run once:

  ```python
  import osmnx as ox
  g = ox.graph_from_place("Silchar, Cachar, Assam, India", network_type="drive")
  ox.save_graphml(g, "data/cached/silchar_drive.graphml")
  ```

  Without the file, `RoadRoutingService` falls back to a synthetic 12x12 grid (this is what CI uses).

## Data Sources Note (ASSUMPTION / VERIFY)

- Road network: OpenStreetMap via `osmnx` (no API key required).
- Hospital capacities & capabilities: **Synthetic** placeholder values in `config/default.yaml` marked `ASSUMPTION, VERIFY`. Must be anchored in published health statistics or local hospital estimates and reviewed before final reporting.
- Vitals data: **Synthetic** generator (`src/ml/vitals_gen.py`) with normal ranges per severity, noise, and deterioration trends.
