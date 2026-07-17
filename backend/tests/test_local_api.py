import io

import pytest
from fastapi.testclient import TestClient

import local_server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(local_server, "OUTPUTS_DIR", tmp_path)

    def fake_engine(image_bytes, quality, out_path, set_stage):
        set_stage("preprocessing")
        set_stage("generating shape")
        set_stage("exporting")
        with open(out_path, "wb") as f:
            f.write(b"glTF-fake-" + quality.encode())

    monkeypatch.setattr(local_server, "run_engine", fake_engine)
    return TestClient(local_server.web_app)


def png(name="ring.png"):
    return ("images", (name, io.BytesIO(b"\x89PNG-fake"), "image/png"))


def submit(client, **data):
    resp = client.post("/generate", files=[png()], data={"quality": "fast", **data})
    return resp


def test_generate_returns_job_id_and_completes(client):
    resp = submit(client)
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    assert job_id.startswith("loc-")
    local_server.job_queue.join()
    body = client.get(f"/status/{job_id}").json()
    assert body == {"state": "done", "stage": "done", "detail": None}


def test_model_serves_glb_after_completion(client):
    job_id = submit(client).json()["job_id"]
    local_server.job_queue.join()
    resp = client.get(f"/model/{job_id}.glb")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "model/gltf-binary"
    assert resp.content == b"glTF-fake-fast"


def test_engine_failure_reports_error_state(client, monkeypatch):
    def boom(image_bytes, quality, out_path, set_stage):
        set_stage("generating shape")
        raise RuntimeError("out of memory")

    monkeypatch.setattr(local_server, "run_engine", boom)
    job_id = submit(client).json()["job_id"]
    local_server.job_queue.join()
    body = client.get(f"/status/{job_id}").json()
    assert body["state"] == "error"
    assert "out of memory" in body["detail"]


def test_multiview_rejected_with_clear_code(client):
    resp = client.post(
        "/generate",
        files=[png("a.png"), png("b.png")],
        data={"quality": "fast", "views": ["front", "back"]},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "multiview_unsupported"


def test_bad_view_tags_still_use_v1_codes(client):
    resp = client.post(
        "/generate", files=[png("a.png"), png("b.png")], data={"quality": "fast"}
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_view"


def test_generate_rejects_bad_type(client):
    resp = client.post(
        "/generate",
        files=[("images", ("doc.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        data={"quality": "fast"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_type"


def test_missing_images_field_uses_error_contract(client):
    resp = client.post("/generate", data={"quality": "fast"})
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "invalid_request"


def test_unknown_and_malformed_job_ids_404(client):
    assert client.get("/status/loc-" + "0" * 32).status_code == 404
    assert client.get("/status/notajob").status_code == 404
    assert client.get("/model/notajob.glb").status_code == 404
