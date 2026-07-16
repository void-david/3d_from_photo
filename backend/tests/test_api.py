import io

import pytest
from fastapi.testclient import TestClient

import modal_app


class FakeCall:
    object_id = "fc-abc123"


class FakeFn:
    def __init__(self):
        self.spawned = []

    def spawn(self, images, cfg):
        self.spawned.append((images, cfg))
        return FakeCall()


@pytest.fixture
def fake_fn(monkeypatch):
    fn = FakeFn()
    monkeypatch.setitem(modal_app.GPU_FUNCTIONS, "fast", fn)
    monkeypatch.setitem(modal_app.GPU_FUNCTIONS, "high", fn)
    return fn


@pytest.fixture
def client(fake_fn):
    return TestClient(modal_app.web_app)


def png(name="ring.png"):
    return ("images", (name, io.BytesIO(b"\x89PNG-fake-bytes"), "image/png"))


def test_generate_returns_job_id(client, fake_fn):
    resp = client.post("/generate", files=[png()], data={"quality": "fast"})
    assert resp.status_code == 200
    assert resp.json() == {"job_id": "fc-abc123"}
    images, cfg = fake_fn.spawned[0]
    assert set(images) == {"front"}
    assert cfg["shape_repo"] == "tencent/Hunyuan3D-2mini"


def test_generate_rejects_bad_type(client):
    resp = client.post(
        "/generate",
        files=[("images", ("doc.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        data={"quality": "fast"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_type"


def test_generate_multiview_needs_views(client):
    resp = client.post(
        "/generate", files=[png("a.png"), png("b.png")], data={"quality": "high"}
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "bad_view"


def test_generate_multiview_routes_views(client, fake_fn):
    resp = client.post(
        "/generate",
        files=[png("front.png"), png("back.png")],
        data={"quality": "high", "views": ["front", "back"]},
    )
    assert resp.status_code == 200
    images, cfg = fake_fn.spawned[0]
    assert set(images) == {"front", "back"}
    assert cfg["shape_repo"] == "tencent/Hunyuan3D-2mv"


def test_generate_missing_images_field_uses_error_contract(client):
    resp = client.post("/generate", data={"quality": "fast"})
    assert resp.status_code == 422
    body = resp.json()["detail"]
    assert body["code"] == "invalid_request"
    assert isinstance(body["message"], str)


class FakeStatusCall:
    def __init__(self, outcome):
        self.outcome = outcome

    def get(self, timeout):
        if self.outcome == "pending":
            raise TimeoutError()
        if self.outcome == "failed":
            raise RuntimeError("CUDA out of memory")
        return {"glb": "fc-abc123.glb"}


@pytest.fixture
def fake_status(monkeypatch):
    def install(outcome):
        class FakeFC:
            @staticmethod
            def from_id(job_id):
                return FakeStatusCall(outcome)

        monkeypatch.setattr(modal_app, "FunctionCall", FakeFC)

    return install


def test_status_running_reports_stage(client, fake_status, monkeypatch):
    fake_status("pending")
    monkeypatch.setattr(modal_app, "stages", {"fc-abc123": "generating shape"})
    resp = client.get("/status/fc-abc123")
    assert resp.json() == {"state": "running", "stage": "generating shape", "detail": None}


def test_status_pending_without_stage_reports_queued(client, fake_status, monkeypatch):
    fake_status("pending")
    monkeypatch.setattr(modal_app, "stages", {})
    assert client.get("/status/fc-abc123").json()["stage"] == "queued"


def test_status_done(client, fake_status):
    fake_status("done")
    body = client.get("/status/fc-abc123").json()
    assert body["state"] == "done"


def test_status_error_surfaces_detail(client, fake_status):
    fake_status("failed")
    body = client.get("/status/fc-abc123").json()
    assert body["state"] == "error"
    assert "CUDA out of memory" in body["detail"]


def test_status_rejects_malformed_job_id(client):
    assert client.get("/status/notajob").status_code == 404


class FakeVolume:
    def reload(self):
        pass


def test_model_serves_glb(client, tmp_path, monkeypatch):
    monkeypatch.setattr(modal_app, "OUTPUTS_DIR", str(tmp_path))
    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    (tmp_path / "fc-abc123.glb").write_bytes(b"glTF-fake-binary")
    resp = client.get("/model/fc-abc123.glb")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "model/gltf-binary"
    assert resp.content == b"glTF-fake-binary"


def test_model_missing_returns_404(client, tmp_path, monkeypatch):
    monkeypatch.setattr(modal_app, "OUTPUTS_DIR", str(tmp_path))
    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    assert client.get("/model/fc-abc123.glb").status_code == 404
