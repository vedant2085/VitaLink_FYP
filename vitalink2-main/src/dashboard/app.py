"""VitaLink v2 Interactive Streamlit + Folium Dashboard (Sections 12 & 16, Step 11).

Provides:
1. Interactive scenario execution (B0, B1, B2, P1, P2) with configurable seed/reliability/loss.
2. Replayable timeline scrubber reconstructing hospital states, ambulance positions,
   active holds, and request broadcasts on a Folium map from the structured event log.
3. E1–E6 30-seed experiment summary tables and figures from `results/`.

Run with: `streamlit run src/dashboard/app.py` (from the repo root)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import folium
import pandas as pd

from src.metrics.analysis import compute_metrics_from_events
from src.metrics.collector import MetricsCollector
from src.sim.engine import SimulationEngine
from src.sim.scenario import (
    HospitalScope,
    VitaLinkConfig,
    hospital_assumption_label,
    load_config,
)

SCENARIO_PATHS: dict[str, str] = {
    "LOW": "config/scenarios/low.yaml",
    "NORMAL": "config/scenarios/normal.yaml",
    "HIGH": "config/scenarios/high.yaml",
    "SURGE": "config/scenarios/surge.yaml",
}


def run_replayable_scenario(
    *,
    scenario: str = "NORMAL",
    strategy: str = "P1",
    seed: int = 42,
    duration_s: float = 86400.0,
    reliability: float | None = None,
    p_loss: float | None = None,
    city: str | None = None,
    hospital_scope: HospitalScope = "all_with_assumptions",
    max_candidates: int | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> tuple[VitaLinkConfig, list[dict[str, Any]], dict[str, Any]]:
    """Run a single deterministic scenario and return config, event log, and summary metrics."""
    cfg = load_config(
        "config/default.yaml",
        scenario_path=SCENARIO_PATHS[scenario],
        seed_override=seed,
        city_path=f"config/cities/{city}.yaml" if city else None,
        hospital_scope=hospital_scope,
    )
    cfg.simulation.duration_s = duration_s
    cfg.logging.backend = "memory"
    if max_candidates is not None:
        cfg.protocol.max_candidates = max_candidates
    if reliability is not None:
        cfg.protocol.hospital_reliability = reliability
        for h in cfg.hospitals:
            h.reliability = reliability
    if p_loss is not None:
        cfg.protocol.p_loss = p_loss

    collector = MetricsCollector(":memory:", run_id=f"dash-{scenario}-{strategy}-{seed}", seed=seed)
    engine = SimulationEngine(cfg, collector, strategy=strategy)
    engine.run(progress_callback=progress_callback)
    events = collector.fetch_events()
    metrics = compute_metrics_from_events(events, hospital_ids=[h.id for h in cfg.hospitals])
    metrics.update(
        {
            "hospital_scope": cfg.hospital_scope,
            "hospitals_verified": cfg.hospital_verified_count,
            "hospitals_total": cfg.hospital_total_count,
            "hospital_assumption_label": hospital_assumption_label(
                cfg.hospital_verified_count,
                cfg.hospital_total_count,
            ),
        }
    )
    collector.close()
    return cfg, events, metrics


def reconstruct_replay_state(
    cfg: VitaLinkConfig,
    events: list[dict[str, Any]],
    t_replay: float,
) -> dict[str, Any]:
    """Reconstruct hospital statuses, active holds, ambulance states, and recent requests at t_replay."""
    hospitals_state: dict[str, dict[str, Any]] = {
        h.id: {
            "id": h.id,
            "name": h.name,
            "lat": h.lat,
            "lon": h.lon,
            "status": h.status.value,
            "verified": h.verified is True,
            "active_holds": 0,
            "admissions": 0,
        }
        for h in cfg.hospitals
    }
    ambulances_state: dict[str, dict[str, Any]] = {
        f"AMB-{i + 1:02d}": {
            "id": f"AMB-{i + 1:02d}",
            "state": "IDLE",
            "assigned_hospital": None,
            "patient_id": None,
            "lat": cfg.hospitals[i % len(cfg.hospitals)].lat if cfg.hospitals else 24.81,
            "lon": cfg.hospitals[i % len(cfg.hospitals)].lon if cfg.hospitals else 92.795,
        }
        for i in range(cfg.ambulances.count)
    }
    active_holds: dict[str, str] = {}
    recent_requests: list[dict[str, Any]] = []

    for ev in events:
        if float(ev["sim_time"]) > t_replay:
            break
        etype = ev["event_type"]
        eid = ev["entity_id"]
        payload = ev["payload"]

        if etype == "HOSPITAL_STATUS_CHANGE" and eid in hospitals_state:
            hospitals_state[eid]["status"] = payload.get("new_status", "OPEN")
        elif etype == "RESERVATION_HELD":
            hid = payload.get("hospital_id")
            if hid in hospitals_state:
                active_holds[str(eid)] = str(hid)
                hospitals_state[str(hid)]["active_holds"] += 1
        elif etype in {"RESERVATION_RELEASED", "RESERVATION_EXPIRED", "RESERVATION_CONSUMED"}:
            hid = active_holds.pop(str(eid), None)
            if hid in hospitals_state:
                hospitals_state[hid]["active_holds"] = max(0, hospitals_state[hid]["active_holds"] - 1)
        elif etype == "TREATMENT_STARTED":
            hid = payload.get("hospital_id")
            if hid in hospitals_state:
                hospitals_state[str(hid)]["admissions"] += 1
        elif etype == "AMBULANCE_STATE_CHANGE" and eid in ambulances_state:
            amb = ambulances_state[str(eid)]
            amb["state"] = payload.get("new_state", amb["state"])
            amb["assigned_hospital"] = payload.get("assigned_hospital")
            amb["patient_id"] = payload.get("patient_id")
            if amb["assigned_hospital"] in hospitals_state and amb["state"] in {"ARRIVED", "HANDED_OVER"}:
                h = hospitals_state[amb["assigned_hospital"]]
                amb["lat"], amb["lon"] = h["lat"], h["lon"]
            elif amb["state"] == "IDLE" and cfg.hospitals:
                idx = int(str(eid).split("-")[1]) - 1
                home = cfg.hospitals[idx % len(cfg.hospitals)]
                amb["lat"], amb["lon"] = home.lat, home.lon
        elif etype == "REQUEST_BROADCAST":
            recent_requests.append(
                {
                    "sim_time": ev["sim_time"],
                    "request_id": eid,
                    "ambulance_id": payload.get("ambulance_id"),
                    "candidates": payload.get("candidates", []),
                }
            )

    return {
        "hospitals": hospitals_state,
        "ambulances": ambulances_state,
        "active_holds_count": len(active_holds),
        "recent_requests": recent_requests[-10:],
    }


def build_folium_map(replay_state: dict[str, Any]) -> folium.Map:
    """Create a Folium map showing hospitals, ambulance markers, and active assignment lines."""
    hospitals = replay_state["hospitals"]
    ambulances = replay_state["ambulances"]

    if hospitals:
        center_lat = sum(h["lat"] for h in hospitals.values()) / len(hospitals)
        center_lon = sum(h["lon"] for h in hospitals.values()) / len(hospitals)
    else:
        center_lat, center_lon = 24.81, 92.795

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")

    for h in hospitals.values():
        color = "green" if h["status"] == "OPEN" else ("orange" if h["status"] == "DIVERTED" else "red")
        popup = (
            f"<b>{h['id']}: {h['name']}</b><br>"
            f"Status: {h['status']}<br>"
            f"Verification: {'VERIFIED' if h['verified'] else 'UNVERIFIED'}<br>"
            f"Active holds: {h['active_holds']}<br>"
            f"Admissions so far: {h['admissions']}"
        )
        folium.Marker(
            location=[h["lat"], h["lon"]],
            popup=folium.Popup(popup, max_width=280),
            tooltip=(
                f"{h['id']} ({'VERIFIED' if h['verified'] else 'UNVERIFIED'}, "
                f"{h['status']}, holds={h['active_holds']})"
            ),
            icon=folium.Icon(
                color=color,
                icon="ok-sign" if h["verified"] else "question-sign",
            ),
        ).add_to(fmap)

    for idx, amb in enumerate(sorted(ambulances.values(), key=lambda a: a["id"])):
        # Slight deterministic offset so co-located IDLE ambulances remain visible
        jitter_lat = ((idx % 3) - 1) * 0.0012
        jitter_lon = ((idx // 3) - 1) * 0.0012
        lat = amb["lat"] + jitter_lat
        lon = amb["lon"] + jitter_lon
        amb_color = "blue" if amb["state"] == "IDLE" else ("darkred" if amb["state"] == "REROUTING" else "cadetblue")
        folium.CircleMarker(
            location=[lat, lon],
            radius=7,
            color=amb_color,
            fill=True,
            fill_opacity=0.85,
            tooltip=f"{amb['id']} [{amb['state']}] -> {amb['assigned_hospital'] or 'None'}",
        ).add_to(fmap)

        target_hid = amb.get("assigned_hospital")
        if target_hid and target_hid in hospitals:
            th = hospitals[target_hid]
            folium.PolyLine(
                locations=[[lat, lon], [th["lat"], th["lon"]]],
                color="crimson" if amb["state"] == "REROUTING" else "royalblue",
                weight=2.5,
                dash_array="5,5" if amb["state"] == "REROUTING" else None,
            ).add_to(fmap)

    return fmap


def main() -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="VitaLink v2 Simulation Dashboard", layout="wide")
    st.title("VitaLink v2: Criticality- & Resource-Aware Ambulance Destination Selection")
    st.caption(
        "Research simulation only (not a medical device; no clinical claims). "
        "Bengaluru uses KTAS-derived vitals with a synthetic-trained classifier; "
        "MIMIC-IV-ED is not evaluated."
    )

    with st.sidebar:
        st.header("Simulation Controls")
        city = "bengaluru"
        st.caption("City: Bengaluru")
        hospital_scope: HospitalScope = st.selectbox(
            "Hospital scope",
            ["all_with_assumptions", "verified_only"],
            index=0,
        )
        try:
            scope_config = load_config(
                "config/default.yaml",
                city_path="config/cities/bengaluru.yaml",
                hospital_scope=hospital_scope,
            )
        except ValueError as exc:
            st.error(f"Cannot run with hospital_scope={hospital_scope}: {exc}")
            st.stop()
        scope_label = hospital_assumption_label(
            scope_config.hospital_verified_count,
            scope_config.hospital_total_count,
        )
        st.metric(
            "Hospitals verified",
            f"{scope_config.hospital_verified_count}/{scope_config.hospital_total_count}",
        )
        st.caption("Map marker: check = verified; question mark = unverified.")
        scenario = st.selectbox("Load Scenario", list(SCENARIO_PATHS.keys()), index=1)
        strategy = st.selectbox("Strategy", ["P1", "P2", "B0", "B1", "B2"], index=0)
        seed = int(st.number_input("Master Seed", min_value=0, max_value=99999, value=42, step=1))
        duration_h = st.slider("Simulated Hours", min_value=2, max_value=24, value=24, step=2)
        reliability = st.slider("Hospital Reliability", min_value=0.60, max_value=1.00, value=0.90, step=0.05)
        p_loss = st.slider("Message Loss (p_loss)", min_value=0.00, max_value=0.20, value=0.02, step=0.02)

    st.warning(scope_label)

    @st.cache_data(show_spinner="Running discrete-event simulation...")
    def _cached_run(
        sc: str,
        st_name: str,
        sd: int,
        dur_h: int,
        rel: float,
        loss: float,
        city_name: str | None,
        hospital_scope_name: HospitalScope,
    ):
        cfg, events, metrics = run_replayable_scenario(
            scenario=sc,
            strategy=st_name,
            seed=sd,
            duration_s=float(dur_h) * 3600.0,
            reliability=rel,
            p_loss=loss,
            city=city_name,
            hospital_scope=hospital_scope_name,
        )
        return cfg.model_dump(mode="json"), events, metrics

    cfg_dict, events, metrics = _cached_run(
        scenario,
        strategy,
        seed,
        duration_h,
        reliability,
        p_loss,
        city,
        hospital_scope,
    )
    cfg = VitaLinkConfig.model_validate(cfg_dict)

    tab_live, tab_exp = st.tabs(["Replayable Scenario & Map", "30-Seed Experiments (E1–E6)"])

    with tab_live:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CRITICAL Median TTT", f"{metrics['critical_ttt_median_s']:.1f} s" if metrics["critical_ttt_median_s"] else "N/A")
        c2.metric("CRITICAL p90 TTT", f"{metrics['critical_ttt_p90_s']:.1f} s" if metrics["critical_ttt_p90_s"] else "N/A")
        c3.metric("Re-route Rate", f"{metrics['reroute_rate'] * 100:.1f}%")
        c4.metric("Failed Admission Rate", f"{metrics['failed_admission_rate'] * 100:.1f}%")
        c5.metric("Gini Hospital Load", f"{metrics['gini_hospital_load']:.3f}")

        max_t = int(cfg.simulation.duration_s)
        t_replay = st.slider("Replay Timestamp (seconds)", min_value=0, max_value=max_t, value=min(max_t, 21600), step=60)
        replay = reconstruct_replay_state(cfg, events, float(t_replay))

        col_map, col_info = st.columns([2, 1])
        with col_map:
            st.subheader(f"Region Map at t = {t_replay} s (Active Holds: {replay['active_holds_count']})")
            fmap = build_folium_map(replay)
            components.html(fmap._repr_html_(), height=500)

        with col_info:
            st.subheader("Hospitals")
            st.dataframe(pd.DataFrame(replay["hospitals"].values()), hide_index=True)
            st.subheader("Ambulances")
            amb_df = pd.DataFrame(replay["ambulances"].values())[["id", "state", "assigned_hospital", "patient_id"]]
            st.dataframe(amb_df, hide_index=True)

        with st.expander("Recent Protocol Broadcasts & Event Log"):
            recent_df = pd.DataFrame([e for e in events if e["sim_time"] <= t_replay][-30:])
            if not recent_df.empty:
                st.dataframe(recent_df[["seq", "sim_time", "event_type", "entity_id"]], hide_index=True)

    with tab_exp:
        results_dir = Path("results") / "bengaluru"
        summary_path = results_dir / "summary_ci95.csv"
        if summary_path.exists():
            summary_df = pd.read_csv(summary_path)
            results_are_labelled = (
                "hospital_assumption_label" in summary_df.columns
                and summary_df["hospital_assumption_label"].eq(scope_label).all()
            )
            if results_are_labelled:
                st.warning(scope_label)
            else:
                st.warning("Experiment results are stale or use a different hospital scope; figures are hidden.")
            st.subheader(f"30-Seed Experiment Summary (Mean ± 95% CI) — {scope_label}")
            st.dataframe(summary_df, hide_index=True)
            fig_dir = results_dir / "figures"
            if results_are_labelled and fig_dir.exists():
                for png in sorted(fig_dir.glob("*.png")):
                    st.image(str(png), caption=png.stem)
        else:
            st.info(
                f"Run `python -m src.metrics.experiments --seeds 30 --city bengaluru "
                f"--hospital-scope {hospital_scope}` "
                f"to populate `{results_dir}/`."
            )


if __name__ == "__main__":
    main()
