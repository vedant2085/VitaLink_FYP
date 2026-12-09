from src.dashboard.app import build_folium_map


def test_hospital_markers_distinguish_verified_from_unverified() -> None:
    replay_state = {
        "hospitals": {
            "H-VERIFIED": {
                "id": "H-VERIFIED",
                "name": "Verified Hospital",
                "lat": 12.97,
                "lon": 77.59,
                "status": "OPEN",
                "verified": True,
                "active_holds": 0,
                "admissions": 0,
            },
            "H-UNVERIFIED": {
                "id": "H-UNVERIFIED",
                "name": "Unverified Hospital",
                "lat": 12.98,
                "lon": 77.60,
                "status": "OPEN",
                "verified": False,
                "active_holds": 0,
                "admissions": 0,
            },
        },
        "ambulances": {},
    }

    map_html = build_folium_map(replay_state).get_root().render()

    assert "ok-sign" in map_html
    assert "question-sign" in map_html
    assert "VERIFIED" in map_html
    assert "UNVERIFIED" in map_html
