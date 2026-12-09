# VitaLink v2: Criticality- and Resource-Aware Hospital Selection for Ambulances

**Team 12 · CSE, NIT Silchar · Supervisor: Dr. Moirangthem Biken Singh**

> **Disclaimer:** This system is a research simulation, **not a medical device**, and makes **no clinical claims**. The default configuration uses synthetic vitals. The Bengaluru demo may explicitly sample KTAS-derived triage vitals with documented assumptions. MIMIC-IV-ED is **not evaluated or used**.

## Research Question

Does criticality- and resource-aware destination selection with timed reservations reduce time to definitive treatment (TTT) and re-routing, compared with going to the nearest hospital?

## VERIFY Checklist (Items Requiring Source or Clinician Review)

All items marked `VERIFY` in the specification must be reviewed with a domain expert or verified against published literature before quoting numbers in the final report:

1. **Condition-to-resource table** (`src/protocol/messages.py`): `CARDIAC`, `STROKE`, `TRAUMA`, `RESPIRATORY`, `MINOR` resource requirements.
2. **Severity thresholds / NEWS2-style early-warning score** (`src/ml/classifier.py`): vitals thresholds for `CRITICAL`, `MODERATE`, `STABLE`.
3. **Hospital capacities & capabilities** (`config/default.yaml`, `data/`): synthetic values anchored in published health statistics or local hospital estimates.
4. **Incident mix and arrival rates** (`config/default.yaml`): condition distribution and hourly Poisson rate `lambda`.
5. **Stabilise-first rule threshold** (`T3` in `src/decision/scoring.py`): expected TTT limit above which a `CRITICAL` patient stabilises at the nearest ED first.
6. **Privacy / DPDP Act applicability** (`V1`, `V2`): applicability of India's Digital Personal Data Protection (DPDP) Act to anonymised prehospital summaries.

## Project Structure

```text
vitalink2/
  config/           # default.yaml, scenarios/*.yaml
  data/             # raw, processed, cached graphs
  src/
    sim/            # engine.py, scenario.py, routing.py
    agents/         # ambulance.py, hospital.py
    protocol/       # messages.py, reservation.py
    decision/       # scoring.py, baselines.py, optimiser.py
    ml/             # vitals_gen.py, classifier.py
    metrics/        # collector.py, analysis.py
    dashboard/      # app.py
  tests/            # unit/, scenarios/ (one per edge case ID)
  notebooks/        # exploration, plots
  README.md
```

## Build Roadmap Status

- [x] **Step 3: Repo and contracts** — directory layout, YAML configs, Pydantic message/entity schemas, state machines, SQLite event log contract, core interface stubs, CI + unit tests.
- [x] **Step 4: Core simulator** — `RoadRoutingService` (with synthetic Silchar grid fallback + OSM support), `HospitalAgent` background Poisson/lognormal load dynamics, `AmbulanceAgent` state machine, `SimulationEngine`, `B0`, and `metrics/analysis.py`.
- [x] **Step 5: Classifier** — synthetic vitals window generator (`vitals_gen.py`), NEWS2-style rule baseline & Random Forest / Gradient Boosting classifiers (`classifier.py`), conservative low-confidence escalation.
- [x] **Step 6: Protocol and reservations** — `ReservationManager` (atomic holds, confirmations, releases, consumption, TTL sweeper), `HospitalAgent.handle_request` (with C5 idempotency), and `ProtocolBus` (window `W`, C1/C4/C6/C8/S4).
- [x] **Step 7: Decision logic (Milestone 1)** — `DecisionModule` (expected TTT, criticality rules, strict `+10 min` STABLE cap, tie-breakers, T3 stabilise-first, safety floor, make-before-break hysteresis), `B1` and `B2` baselines, full `P1` loop.
- [x] **Step 8: Edge cases (C1–V2)** — 32 explicit scenario tests in [tests/scenarios/test_edge_cases.py](tests/scenarios/test_edge_cases.py) covering communication, reservation, patient, routing, system/fairness, and privacy rules.
- [x] **Step 9: Experiments (E1–E6)** — 30-seed paired experiment runner with 95% CIs and Matplotlib figures in `src/metrics/experiments.py` and `results/`.
- [x] **Step 10: Optional upgrade (Optimiser / RL)** — conflict-free multi-ambulance Hungarian & 0-1 ILP assignment (`P2`) in `src/decision/optimiser.py`.
- [x] **Step 11: Dashboard and demo (Milestone 2)** — interactive Streamlit + Folium replayable map & 30-seed results viewer in `src/dashboard/app.py`.

## Running Tests, Experiments & Dashboard

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest
python -m src.metrics.experiments --seeds 30 --out results
streamlit run src/dashboard/app.py
```

Run all commands from the repository root (config and scenario paths are relative).

## Methodology Notes

- **MIMIC-IV-ED — not evaluated:** MIMIC-IV-ED is not used in the Bengaluru demo. No MIMIC model,
  evaluation, or result is claimed. The optional pipeline code remains for possible future work.
- **KTAS real-vitals evidence:** use
  `python scripts/evaluate_ktas_classifiers.py --feature-set ambulance_available` for the
  monitor-available comparison (age/sex when present plus six vitals). The simulator can use
  `vitals.source: ktas` with `data/raw/ktas_ed_triage.csv`; its sampler maps KTAS 1–2 to CRITICAL,
  3 to MODERATE, and 4–5 to STABLE (ASSUMPTION, VERIFY). KTAS has one triage reading per patient;
  the demo repeats that reading into six samples with small seeded noise. This is not an observed
  time series. The simulator's classifier remains synthetic-trained.
- **Bengaluru hospital scope:** the dashboard and experiment runner default to
  `hospital_scope=all_with_assumptions`, retaining unverified OSM candidates with explicit
  fallback assumptions. Every dashboard/run label reports the verified count out of the
  full inventory. `--hospital-scope verified_only` filters to verified hospitals and fails
  unless at least five are verified. No hospital is marked verified automatically.
- The Bengaluru overlay explicitly selects KTAS-derived vitals; the global default remains
  synthetic. The simulation classifier remains synthetic-trained and is not the KTAS model.
  **KTAS vitals feed the simulation; the KTAS classifier is evaluated separately.**
- **City experiments:** `python -m src.metrics.experiments --seeds 30 --city bengaluru
  --hospital-scope all_with_assumptions` writes to `results/bengaluru/`; Silchar is out
  of scope for the presentation demo.
- **Routing benchmark:** `python scripts/benchmark_routing.py --city bengaluru --pairs 100`
  compares exact route calls with cached estimates, reporting precomputation cost, query speedup,
  amortized speedup, and time error. The fast estimate is used only when there are no active
  closures or disruptions; modified roads use exact routing.
- **Candidate and incident controls:** optional `protocol.max_candidates` limits the nearest
  eligible hospitals consistently across broadcast, baselines, fallback, and P2. Incident
  locations default to the historical seeded uniform sampler; `road_class` and `density` modes
  are optional and require verified local inputs as applicable.
- **Road network:** `RoadRoutingService` loads `data/cached/silchar_drive.graphml` if it exists; otherwise it uses a synthetic 12x12 grid (750 m spacing) around Silchar. Nothing in this repo downloads the OSM graph automatically; see `data/README.md` to create the cache. CI always uses the synthetic grid.
- **Hospital inputs:** `config/default.yaml` continues to use its original four inline synthetic hospitals. A config may instead set `hospitals_file` to a hospital CSV; inline `hospitals` and `hospitals_file` cannot be used together. Tier templates are in `config/tiers.yaml`; their capacity and timing values are `ASSUMPTION, VERIFY`, not sourced clinical facts. Explicit `UNKNOWN` tiers use T3 template defaults for simulation only, while retaining the `UNKNOWN` and unverified labels. Optional `hospital_overrides_file` entries must include a source for every override. See `data/README.md` for the CSV schema.
- **City data:** `config/cities/bengaluru.yaml` is the only city overlay and selects the OSM Bengaluru administrative boundary for the showcase. Run `python scripts/fetch_city.py --place "Bengaluru, India" --name bengaluru` to create its local graph and OSM hospital inventory; the fetch is manual and not part of CI. OSM place bounds and coverage are documented in `data/README.md`.
- **Time to treatment (TTT):** measured from the moment the patient is loaded into the ambulance to treatment start. Dispatch, travel-to-scene and scene time are excluded, and patients still unserved at the end of a run are not included in TTT statistics.
- **Paired seeds:** for a given seed all strategies share the same incident stream, and each hospital's background load uses its own stream that is independent of the strategy (`HospitalAgent.rng`); strategy-dependent draws (response delays, reliability checks, length of stay of ambulance patients) use `HospitalAgent.protocol_rng`.
- **Conservative severity rule (P4):** the classifier's raw prediction and confidence are stored on the patient; the low-confidence one-level escalation is applied once, in `DecisionModule.effective_severity`.
- **Baselines and reliability:** B0/B1/B2 do not use reservations, so hospital reliability (E3) and message loss (E5) do not affect them by construction.
- **Results:** files in `results/` were generated before the fixes listed in the changelog below and should be regenerated with the experiment command above.

## Changelog

- Fixed double application of the conservative low-confidence severity rule (engine + decision module).
- Fixed NEWS2 rule baseline scoring 0 for fractional vitals that fell between integer bands.
- Fixed `hungarian_assign` slot capacity and added an exact per-resource feasibility pass.
- Separated hospital background-load RNG from strategy-dependent draws (true paired seeds).
- Declared `scipy` as a dependency; removed deprecated `use_container_width` from the dashboard.
