import importlib
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from christmas_tree.common.utils import load_coordinates
from tests.test_scanner import _make_synthetic_cone_tree, _simulate_view


class FakeNeoPixel:
    def __init__(self, pin, n, auto_write=False, pixel_order=None, brightness=1.0):
        self._buf = [(0, 0, 0)] * n
        self.show_count = 0

    def __setitem__(self, index, color):
        self._buf[index] = color

    def __getitem__(self, index):
        return self._buf[index]

    def fill(self, color):
        self._buf = [color] * len(self._buf)

    def show(self):
        self.show_count += 1


@pytest.fixture
def server_module(tmp_path, monkeypatch):
    """Import christmas_tree.rpi.server with mocked hardware and isolated tmp coordinates path."""
    monkeypatch.chdir(tmp_path)

    fake_board = types.ModuleType("board")
    fake_board.D21 = "D21"
    fake_neopixel = types.ModuleType("neopixel")
    fake_neopixel.NeoPixel = FakeNeoPixel
    fake_neopixel.RGB = "RGB"

    monkeypatch.setitem(sys.modules, "board", fake_board)
    monkeypatch.setitem(sys.modules, "neopixel", fake_neopixel)
    sys.modules.pop("christmas_tree.rpi.server", None)

    module = importlib.import_module("christmas_tree.rpi.server")
    yield module
    sys.modules.pop("christmas_tree.rpi.server", None)


def test_scan_config_and_pattern(server_module):
    client = server_module.app.test_client()

    res = client.get("/scan/config")
    assert res.status_code == 200
    cfg = res.get_json()
    assert cfg["total_leds"] == 500
    assert cfg["id_bits"] == 9
    assert cfg["parity_bits"] == 4
    assert len(cfg["hamming_cols"]) == 9
    assert cfg["code_bits"] == 14
    assert cfg["mode"] == "rg"
    assert len(cfg["sequence"]) == 16
    assert cfg["sequence"][0] == {"kind": "on"}
    assert cfg["sequence"][-1] == {"kind": "off"}

    res_mono = client.get("/scan/config?mode=mono")
    assert res_mono.status_code == 200
    cfg_mono = res_mono.get_json()
    assert cfg_mono["mode"] == "mono"
    assert len(cfg_mono["sequence"]) == 30

    res_rgb = client.get("/scan/config?mode=rgb")
    assert res_rgb.status_code == 200
    cfg_rgb = res_rgb.get_json()
    assert cfg_rgb["mode"] == "rgb"
    assert len(cfg_rgb["sequence"]) == 12

    # Pattern: on (zero-blue Warm RG: brightness, round(0.72*brightness), 0)
    res = client.post("/scan/pattern", json={"kind": "on", "brightness": 100})
    assert res.status_code == 204
    assert all(px == (100, 72, 0) for px in server_module.pixels._buf)

    # Pattern: rg_bit [0, 1] == 1 (zero blue!)
    res = client.post("/scan/pattern", json={"kind": "rg_bit", "bits": [0, 1], "value": 1, "brightness": 100})
    assert res.status_code == 204
    assert server_module.pixels[0] == (0, 0, 0)
    assert server_module.pixels[1] == (100, 0, 0)
    assert server_module.pixels[2] == (0, 72, 0)
    assert server_module.pixels[3] == (100, 72, 0)

    # Pattern: rgb_bit [0, 1, 2] == 1
    res = client.post("/scan/pattern", json={"kind": "rgb_bit", "bits": [0, 1, 2], "value": 1, "brightness": 90})
    assert res.status_code == 204
    assert server_module.pixels[0] == (0, 0, 0)
    assert server_module.pixels[1] == (90, 0, 0)
    assert server_module.pixels[2] == (0, 90, 0)
    assert server_module.pixels[7] == (90, 90, 90)

    # Pattern: warm mono bit 0 == 1 (odd LED indices lit)
    res = client.post("/scan/pattern", json={"kind": "bit", "bit": 0, "value": 1, "brightness": 100})
    assert res.status_code == 204
    assert server_module.pixels[0] == (0, 0, 0)
    assert server_module.pixels[1] == (100, 72, 0)
    assert server_module.pixels[2] == (0, 0, 0)
    assert server_module.pixels[3] == (100, 72, 0)

    # Pattern: off
    res = client.post("/scan/pattern", json={"kind": "off"})
    assert res.status_code == 204
    assert all(px == (0, 0, 0) for px in server_module.pixels._buf)

    # Invalid requests
    assert client.post("/scan/pattern", json={"kind": "bogus"}).status_code == 400
    assert client.post("/scan/pattern", json={"kind": "bit", "bit": 99, "value": 1}).status_code == 400
    assert client.post("/scan/pattern", json={"kind": "bit", "bit": 0, "value": 2}).status_code == 400
    assert client.post("/scan/pattern", json={"kind": "rg_bit", "bits": [], "value": 1}).status_code == 400
    assert client.post("/scan/pattern", json={"kind": "rg_bit", "bits": [0, 1, 2], "value": 1}).status_code == 400
    assert client.post("/scan/pattern", json={"kind": "rgb_bit", "bits": [], "value": 1}).status_code == 400
    assert client.post("/scan/pattern", json={"kind": "rgb_bit", "bits": [0, 1, 2, 3], "value": 1}).status_code == 400


def test_scan_reconstruct_preview_save_backup_and_hot_reload(server_module, tmp_path):
    client = server_module.app.test_client()

    # Starts in capture-only mode because tmp_path has no coordinates.csv yet
    assert client.get("/status").get_json()["ready"] is False

    # Build 3 synthetic views
    gt = _make_synthetic_cone_tree(n_leds=80, seed=11)
    rng = np.random.default_rng(3)
    raw_views = []
    for angle_deg in (0.0, 95.0, 210.0):
        rad = np.deg2rad(angle_deg)
        cam_pos = np.array([3.0 * np.sin(rad), 0.0, 3.0 * np.cos(rad)])
        v = _simulate_view(gt, cam_pos, np.zeros(3), occlusion_rate=0.15, noise_px=0.5, rng=rng)
        raw_views.append(
            {
                "width": v.width,
                "height": v.height,
                "focal_length": v.focal_length,
                "points": [[lid, px, py] for lid, (px, py) in v.points.items()],
            }
        )

    # 1. Preview only (save=False) -> does not write coordinates.csv
    res = client.post("/scan/reconstruct", json={"views": raw_views, "save": False})
    assert res.status_code == 200
    data = res.get_json()
    assert data["saved"] is False
    assert data["backup_path"] is None
    assert data["num_views_used"] == 3
    assert data["mapped_leds"] >= 65
    assert not (tmp_path / "coordinates.csv").exists()
    assert client.get("/status").get_json()["ready"] is False

    # 2. Seed an existing coordinates.csv to verify backup protection before overwriting
    orig_file = tmp_path / "coordinates.csv"
    orig_file.write_text("0, 1.0, 2.0, 3.0\n")

    with patch("christmas_tree.rpi.light_show.kill_child_processes"):
        res = client.post("/scan/reconstruct", json={"views": raw_views, "save": True})
    assert res.status_code == 200
    data = res.get_json()
    assert data["saved"] is True
    assert data["backup_path"] is not None
    assert Path(data["backup_path"]).read_text() == "0, 1.0, 2.0, 3.0\n"

    # New coordinates.csv written & server hot-reloaded to ready=True
    loaded = load_coordinates(str(orig_file))
    assert len(loaded) == data["mapped_leds"]
    assert client.get("/status").get_json()["ready"] is True
    assert len(client.get("/coords").get_json()["coords"]) == data["mapped_leds"]


def test_home_renders_scan_tab(server_module):
    client = server_module.app.test_client()
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert 'id="tab-scan"' in html
    assert 'id="panel-scan"' in html
    assert "scan.js" in html


def test_ssl_context_detection(server_module, tmp_path, monkeypatch):
    # No certs yet -> None
    assert server_module._get_ssl_context() is None

    certs_dir = tmp_path / "certs"
    certs_dir.mkdir()
    cert = certs_dir / "cert.pem"
    key = certs_dir / "key.pem"
    cert.write_text("dummy cert")
    key.write_text("dummy key")

    assert server_module._get_ssl_context() == ("certs/cert.pem", "certs/key.pem")

    monkeypatch.setenv("DISABLE_HTTPS", "1")
    assert server_module._get_ssl_context() is None


def test_scan_pattern_leds(server_module):
    client = server_module.app.test_client()

    res = client.post("/scan/pattern", json={"kind": "leds", "ids": [0, 5, 10], "color": [100, 150, 200]})
    assert res.status_code == 204
    assert server_module.pixels[0] == (100, 150, 200)
    assert server_module.pixels[5] == (100, 150, 200)
    assert server_module.pixels[1] == (0, 0, 0)

    res_c = client.post(
        "/scan/pattern",
        json={"kind": "leds", "colors": [[2, 255, 0, 0], [3, 0, 255, 0]]},
    )
    assert res_c.status_code == 204
    assert server_module.pixels[2] == (255, 0, 0)
    assert server_module.pixels[3] == (0, 255, 0)
    assert server_module.pixels[0] == (0, 0, 0)


def test_remote_lab_debug_lifecycle(server_module, tmp_path):
    import io
    import tarfile

    server_module.state.debug_dir = tmp_path / "debug_scans"
    server_module.state.debug_pending_cmd = None
    server_module.state.debug_runs.clear()
    client = server_module.app.test_client()

    # Trigger recipe
    trig = client.post(
        "/scan/debug/trigger",
        json={
            "run_id": "exp_test",
            "settle_ms": 100,
            "steps": [
                {"label": "on", "pattern": {"kind": "on", "brightness": 120}},
                {"label": "off", "pattern": {"kind": "off"}},
            ],
        },
    )
    assert trig.status_code == 200
    assert trig.get_json()["run_id"] == "exp_test"

    # Phone polls and picks up command
    poll1 = client.get("/scan/debug/command")
    assert poll1.status_code == 200
    cmd = poll1.get_json()["command"]
    assert cmd["run_id"] == "exp_test"
    assert len(cmd["steps"]) == 2

    # Second poll returns null; status shows phone connected
    assert client.get("/scan/debug/command").get_json()["command"] is None
    st = client.get("/scan/debug/status").get_json()
    assert st["phone_connected"] is True

    # Phone uploads frames and finishes
    up = client.post(
        "/scan/debug/frame/exp_test/000_on",
        data=b"\xff\xd8\xfffakejpg",
        content_type="image/jpeg",
    )
    assert up.status_code == 200
    assert up.get_json()["saved"] == "000_on.jpg"

    fin = client.post(
        "/scan/debug/finish/exp_test",
        json={"status": "done", "width": 768, "height": 576},
    )
    assert fin.status_code == 200

    # Inspect run + download tar.gz bundle
    run_info = client.get("/scan/debug/run/exp_test").get_json()
    assert "000_on.jpg" in run_info["files"]
    assert "meta.json" in run_info["files"]
    assert run_info["meta"]["width"] == 768

    bundle = client.get("/scan/debug/run/exp_test/bundle.tar.gz")
    assert bundle.status_code == 200
    with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as tar:
        names = set(tar.getnames())
        assert "000_on.jpg" in names
        assert "meta.json" in names
