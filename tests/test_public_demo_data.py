"""Public demo must expose only the curated data bundle."""

from datetime import datetime, timedelta
import json
from pathlib import Path

from fastapi import HTTPException
import pytest

from fl_space.research.service import ResearchService
from web import server
from web.link_replay_routes import WETLINKS_DATA


def test_public_demo_library_uses_curated_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    demo = tmp_path / "deploy" / "demo_data" / "library"
    demo.mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "文献").mkdir()
    monkeypatch.setattr(server, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(server, "PUBLIC_DEMO", True)

    assert server._library_roots() == [("公开演示文献", demo.resolve())]
    service = ResearchService(tmp_path, public_demo=True)
    assert service._library_roots() == [("公开演示文献", demo.resolve())]


def test_public_demo_experiment_paths_stay_in_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    demo = tmp_path / "deploy" / "demo_data" / "experiments"
    selected = demo / "selected" / "validation_summary.json"
    selected.parent.mkdir(parents=True)
    selected.write_text("{}", encoding="utf-8")
    unrelated = tmp_path / "other" / "validation_summary.json"
    unrelated.parent.mkdir()
    unrelated.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(server, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(server, "PUBLIC_DEMO", True)

    assert server._experiment_summary_files() == [selected]
    assert server._safe_project_path("deploy/demo_data/experiments/selected/validation_summary.json") == selected
    with pytest.raises(HTTPException) as exc:
        server._safe_project_path("other/validation_summary.json")
    assert exc.value.status_code == 403


def test_wetlinks_bundle_preserves_measurement_offsets_and_missing_values():
    data = json.loads(WETLINKS_DATA.read_text(encoding="utf-8"))
    assert data["source"]["license"] == "CC BY-SA 4.0"
    window = data["window"]
    start = datetime.fromisoformat(window["start"])
    end = datetime.fromisoformat(window["end_exclusive"])
    assert (end - start).total_seconds() == window["duration_seconds"]
    assert window["timezone"] is None
    assert {site["id"]: len(site["samples"]) for site in data["sites"]} == {
        "enschede": 55,
        "osnabrueck": 69,
    }
    missing_uploads = 0
    for site in data["sites"]:
        assert f"/blob/{data['source']['revision']}/" in site["source_url"]
        offsets = [sample["offset_seconds"] for sample in site["samples"]]
        assert offsets == sorted(set(offsets))
        for offset, sample in zip(offsets, site["samples"]):
            assert 0 <= offset < window["duration_seconds"]
            assert datetime.fromisoformat(sample["timestamp"]) == start + timedelta(seconds=offset)
            missing_uploads += sample["upload_bps"] is None
    assert missing_uploads == 7
