"""Verify the editor's website entry and isolated snapshot API."""

from fastapi.testclient import TestClient
import pytest

from web import server


@pytest.mark.parametrize("public_demo", [False, True])
def test_formation_entry_analyzes_without_changing_training_session(monkeypatch, public_demo):
    monkeypatch.setattr(server, "PUBLIC_DEMO", public_demo)
    monkeypatch.setattr(server, "AUTH_ENABLED", public_demo)
    monkeypatch.setattr(server, "AUTH_USER", "formation-test")
    monkeypatch.setattr(server, "AUTH_PASSWORD", "formation-test-password")
    monkeypatch.setattr(server, "TRAINING_RUNTIME", server.TrainingRuntime())

    with TestClient(server.create_app(), base_url="https://spacefl.test") as client:
        if public_demo:
            assert client.get("/formation", follow_redirects=False).status_code == 302
            assert client.post("/api/formation/analyze", json={}).status_code == 401
            assert client.post("/api/formation/optimize", json={}).status_code == 401
            assert client.post("/api/formation/joint", json={}).status_code == 401
            login = client.post(
                "/login",
                data={"username": "formation-test", "password": "formation-test-password"},
                follow_redirects=False,
            )
            assert login.status_code == 302 and login.headers["location"] == "/"

        session_before = client.get("/api/session").json()
        assert 'href="/formation"' in client.get("/").text
        page = client.get("/formation")
        assert page.status_code == 200 and "/assets/formation.js" in page.text
        assert client.get("/assets/formation.js").status_code == 200
        assert client.get("/assets/formation.css").status_code == 200
        assert client.get("/assets/formation-3d.js").status_code == 200
        assert client.get("/assets/formation-period.js").status_code == 200
        assert client.get("/assets/formation-optimizer.js").status_code == 200
        assert client.get("/assets/formation-joint.js").status_code == 200
        demo = client.get("/assets/formation-bridge.json").json()
        request = {
            "plan": demo["plan"],
            "grid": {"phase_satellite": 6, "raan_plane": 2},
            "settings": {"min_redundancy": 0.9},
            "workload": {"validation_times_s": [705, 2105, 3505, 4905]},
        }
        joint = client.post("/api/formation/joint", json=request)
        assert joint.status_code == 200
        selected = joint.json()["cases"]["joint_service"]
        assert selected["validation"]["delivered_bytes"] == 160_000_000
        assert not selected["pointing_control"]["rows"][3]["meets_network_constraint"]
        assert (
            client.post("/api/formation/analyze", json=selected["plan"]).json()["graph"][
                "active_links"
            ]
            == 6
        )
        assert client.post("/api/formation/joint", json={**request, "fl": {}}).status_code == 422
        request["grid"]["phase_offsets_deg"] = [-2, -1, 0, 1, 2]
        assert client.post("/api/formation/joint", json=request).status_code == 422
        response = client.post("/api/formation/optimize", json={"plan": demo["plan"]})
        assert response.status_code == 200
        assert response.json()["recommendation"]["metrics"]["redundant_fraction"] > 0.99

        response = client.get("/api/formation/default")
        assert response.status_code == 200
        plan = response.json()
        analysis = client.post("/api/formation/analyze", json=plan)
        assert analysis.status_code == 200
        assert analysis.json()["graph"]["active_links"] == len(plan["links"])
        assert analysis.json()["scene"]["reference_frame"] == "ECEF"

        period = client.post("/api/formation/period?minimum_separation_km=1", json=plan)
        assert period.status_code == 200
        assert period.json()["duration_s"] == pytest.approx(analysis.json()["scene"]["period_s"])
        assert period.json()["plan"] == plan
        assert (
            client.post("/api/formation/period?minimum_separation_km=-1", json=plan).status_code
            == 422
        )

        plan["links"] = []
        empty = client.post("/api/formation/analyze", json=plan).json()
        assert empty["graph"]["active_links"] == 0
        assert len(empty["graph"]["components"]) == len(plan["satellites"])
        assert client.get("/api/session").json() == session_before
        if public_demo:
            assert client.post("/api/session/reset").status_code == 403
