"""Integration tests for PRISM VJ FastAPI REST API and bidirectional WebSocket stream."""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient

from prism_vj.server import create_app


def test_rest_api_and_websocket_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "rig.yaml"
    app = create_app(config_path=cfg_path, enable_osc=False)

    with TestClient(app) as client:
        # 1. Health & Index PWA
        assert client.get("/api/health").status_code == 200
        idx = client.get("/")
        assert idx.status_code == 200
        assert "PRISM VJ" in idx.text

        # 2. Initial state hydration
        state_resp = client.get("/api/state").json()
        assert len(state_resp["fixtures"]) == 5
        assert len(state_resp["programs"]) == 8
        assert len(state_resp["palettes"]) == 8

        # 3. Live control patch
        ctrl = client.patch(
            "/api/control",
            json={"program": "plasma_cathedral", "palette": "biolume", "brightness": 0.85, "speed": 0.7},
        ).json()
        assert ctrl["state"]["program"] == "plasma_cathedral"
        assert ctrl["state"]["palette"] == "biolume"
        assert abs(ctrl["state"]["brightness"] - 0.85) < 1e-6

        # 4. Drop hit & tap tempo
        drop = client.post("/api/fx/drop", json={"advance_program": True}).json()
        assert drop["triggered"] is True
        assert drop["program"] != "plasma_cathedral"

        tap = client.post("/api/bpm/tap").json()
        assert 60.0 <= tap["bpm"] <= 200.0

        # 5. Fixture CRUD persisted to YAML
        new_fx = {
            "id": "custom-dig-next-test",
            "name": "Stage Truss",
            "host": "192.168.4.44",
            "port": 4048,
            "led_count": 240,
            "hardware": "dig-next-2",
            "shape": "bar",
            "role": "overhead",
            "simulated": True,
            "enabled": True,
        }
        assert client.post("/api/fixtures", json=new_fx).status_code == 200
        assert cfg_path.exists()
        assert any(f["id"] == "custom-dig-next-test" for f in client.get("/api/fixtures").json()["fixtures"])
        assert client.delete("/api/fixtures/custom-dig-next-test").status_code == 200

        # 6. WebSocket real-time telemetry & pixel frame stream
        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert "snapshot" in hello

            ws.send_json({"type": "xy", "x": 0.82, "y": 0.64})
            frame = ws.receive_json()
            assert frame["type"] == "frame"
            assert "pixels" in frame
            assert len(frame["pixels"]) == 5
            first_b64 = next(iter(frame["pixels"].values()))
            raw_rgb = base64.b64decode(first_b64)
            assert len(raw_rgb) > 0 and len(raw_rgb) % 3 == 0
