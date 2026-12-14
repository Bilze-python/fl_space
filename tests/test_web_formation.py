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
        demo = client.get("/assets/formation-bridge.json").json()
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
