# VitaLink v2 Data Directory

- `raw/`: Public/synthetic datasets and local-only inputs. Credentialed patient data such as MIMIC-IV-ED must never be committed, copied into shared artifacts, or distributed.
- To compare the `KTAS_expert` 5-class and 3-class targets with real-only cross-validation, run `python3 scripts/evaluate_ktas_classifiers.py --feature-set ambulance_available`. This uses age/sex when present plus SBP, DBP, HR, RR, BT, and Saturation; it excludes triage-context and post-triage fields. Fold-local imputation is used. Aggregate results, learning curves, and confusion matrices are saved under `results/classifier/ktas_vitals_only/`. Use `--feature-set all` only to reproduce the older triage-context evaluation. Both are research-only, not clinical validation.
- The KTAS demo sampler reads the locally ignored `data/raw/ktas_ed_triage.csv` in memory and writes no patient rows or pool files. KTAS contains one triage observation per patient; six simulated observations repeat it with seeded Gaussian noise (HR 1 bpm, SpO2 0.5%, SBP/DBP 1 mmHg, RR 0.5/min, temperature 0.05 C SD). This repeated-window construction is an explicit simulation assumption, not a measured time series. The KTAS-to-simulator mapping is KTAS 1–2 CRITICAL, 3 MODERATE, and 4–5 STABLE (ASSUMPTION, VERIFY).
- To compare NEWS2, Gradient Boosting, XGBoost, KNN, and Random Forest on the same real-only validation protocol, run `python3 scripts/compare_ktas_requested_models.py`. Its accuracy table and explanation are saved under `results/classifier/requested_models/`; NEWS2 is 3-class only because it does not produce five KTAS levels.
- `processed/`: Processed simulation outputs and SQLite event logs (`events.db`).
- `processed/hospitals_<city>.csv`: Optional hospital list consumed when `hospitals_file` is set in a config. Required columns: `id,name,lat,lon,tier,osm_id,source,verified`; fetched rows start with `tier=UNKNOWN` and `verified=false`. Confirm the hospital and tier manually, set `verified` to `true` only after review, and retain the OSM feature link in `source`. Explicit `tier=UNKNOWN` rows load with the T3 template as a simulation fallback while preserving the `UNKNOWN` tier and `verified=false`; this is an illustrative fallback, not evidence that the facility is T3. Missing coordinates, duplicate IDs, and unsupported tier values are rejected.
- Bengaluru simulations default to `hospital_scope=all_with_assumptions`, retaining the full inventory while labelling the verified count and unverified assumptions. `verified_only` includes only manually verified rows and stops with an error when fewer than five are verified. Neither scope changes a hospital's verification status.
- `processed/hospital_overrides_<city>.yaml`: Optional per-hospital overrides selected by `hospital_overrides_file`. Each override is an object containing `value` and a non-empty `source`; resource overrides are nested under `total_resources`. For example:

  ```yaml
  H1:
    total_resources:
      ICU_BED:
        value: 8
        source: "Hospital capacity page: https://example.org/capacity"
  ```

- `config/tiers.yaml` supplies the T1/T2/T3 defaults. Every capacity and delay there is an illustrative `ASSUMPTION, VERIFY`, derived from the current synthetic config; verify or replace it before interpreting results.
- `cached/`: Cached OpenStreetMap road graphs (`.graphml`). `scripts/fetch_city.py` downloads a drive graph, keeps its largest strongly connected component, and writes the hospital CSV. It is a manual command and is never run by CI. From the repository root:

  ```python
  python scripts/fetch_city.py --place "Bengaluru, India" --name bengaluru
  ```

  To select a bounded rectangle, append `--bbox WEST SOUTH EAST NORTH` (WGS-84 degrees). To select a bounded radius, use `--center-lat LAT --center-lon LON --radius-km KM`. Existing graph and CSV files are reused; pass `--force` to fetch them again. Add `--include-clinics` to include `amenity=clinic`. The fetcher queries `amenity=hospital` and `healthcare=hospital` separately, deduplicates same-name features within 100 m, and prints the resulting inventory count. OSMnx also caches API responses locally under `cache/`; this directory is ignored by Git. Counts can change with OSM edits and are not claims of completeness or verification.

## Bengaluru showcase area

The showcase uses the Bengaluru administrative place returned by OpenStreetMap Nominatim as relation `7902476` (“Bengaluru”). Its reported bounds are south 12.8334905, north 13.1426196, west 77.4598797, east 77.7840639. The full city boundary produced 1,072 deduplicated OSM hospital candidates in the fetched snapshot. To meet the roughly-200 target, the configured hospital inventory is the central Bengaluru 7.5 km square centered at 12.9716, 77.5946: west 77.5600312, south 12.9379133, east 77.6291688, north 13.0052867. Exactly 200 candidate feature centroids from the citywide snapshot fall in this rectangle; `hospitals_bengaluru_core.csv` is that filtered list. The road graph remains citywide. This is a geometric filter of OSM data, not a separately asserted administrative boundary.

Before researching hospital tiers, create an editable pre-filter review sheet:

```bash
python scripts/prefilter_hospitals.py
```

By default, this reads `hospitals_bengaluru_core.csv`, writes `hospital_review_bengaluru.csv`, and leaves the source inventory unchanged. It flags likely non-hospitals, unnamed entries, invalid coordinates, and nearby name matches, preferring relations/ways over nodes. These are review hints, not automatic deletion decisions; clear false-positive flags before deciding what to remove. The script refuses to overwrite an existing review sheet unless `--force` is supplied, because that would discard manual edits. The review sheet includes `source_url`, `retrieved_on`, and `evidence_type` fields so provisional leads can be distinguished from verified findings and their retrieval date retained; record caveats and field-to-source mappings in `notes`. In the current 200-row snapshot, its heuristics flagged 7 possible duplicates, 58 non-hospital names, and 5 unnamed entries, leaving 130 unflagged candidates. This differs from the rough 50–70 estimate; inspect the sheet rather than forcing the count by assumption.

To verify candidates by hand, open each `source` OSM feature link, check the feature’s name and location, remove duplicate/non-hospital entries, select a tier using a hospital or public directory source, and set `verified=true` only after that review. `retrieved_on` is when the cited page was checked, not necessarily its publication date. Mark `status=open` as provisional in `notes` when the supporting source is undated or historical; it is not proof of current operation. All fetched rows currently have `tier=UNKNOWN` and `verified=false`; they load using the illustrative T3 fallback without changing either review field. Do not treat fallback resources as verified capacity. The fetcher deliberately does not infer a hospital tier from OSM tags.

For a live check of whether each OSM object still exists and remains tagged as a hospital, run this from the repository root on macOS:

```bash
python3 data/processed/verify_hospitals_osm.py
```

It reads `hospitals_bengaluru_core.csv` beside the script, queries one OSM object per second, and writes `hospitals_bengaluru_core_osm_checked.csv` in the same directory. It prints each row before querying and saves a checkpoint after each completed request; rerunning resumes from that checkpoint. The output adds `osm_check_status` and `osm_name_match`; it deliberately leaves `verified` unchanged. This check confirms only the current OSM object and tags, not that the real-world facility is open, its location is correct, or its tier/capacities are verified. Review those separately using official sources.

## MIMIC-IV-ED — not evaluated

MIMIC-IV-ED is not used for this presentation demo. No MIMIC data, model, evaluation, or result is included or claimed. The optional local-only pipeline remains in the codebase for future work; credentialed source rows must never be committed or shared.

## Data Sources Note (ASSUMPTION / VERIFY)

- Hospital locations and road network: OpenStreetMap via `osmnx` and Nominatim/Overpass (no API key required). Cite “© OpenStreetMap contributors” and the ODbL; see [OpenStreetMap copyright](https://www.openstreetmap.org/copyright), [hospital tag](https://wiki.openstreetmap.org/wiki/Tag:amenity%3Dhospital), and [healthcare key](https://wiki.openstreetmap.org/wiki/Key:healthcare). OSM features are community-mapped, may be incomplete or stale, and are not independently verified by the fetcher.
- Hospital capacities & capabilities: **Synthetic** placeholder values in `config/default.yaml` marked `ASSUMPTION, VERIFY`. Must be anchored in published health statistics or local hospital estimates and reviewed before final reporting.
- Vitals data: the default remains **synthetic** (`src/ml/vitals_gen.py`). The explicit KTAS demo source is a class-conditioned sample from one triage observation, repeated with small seeded noise; its apparent six-reading window is synthetic.
