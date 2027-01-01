from dataclasses import dataclass, field
import io
import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import board
import neopixel
from flask import Flask, Response, jsonify, render_template, request, send_file

from christmas_tree.common import effect_registry
from christmas_tree.common.scanner import (
    CameraView,
    get_pattern_mask,
    get_rg_pattern_colors,
    get_rgb_pattern_colors,
    get_scan_sequence,
    hamming_data_columns,
    hamming_parity_bits,
    num_code_bits,
    num_id_bits,
    reconstruct_3d,
)
from christmas_tree.common.settings import (
    GPIO_PIN,
    PATH_SAVE,
    PIXEL_BRIGHTNESS,
    TOTAL_LEDS,
)
from christmas_tree.common.utils import (
    kill_child_processes,
    load_coordinates,
    save_coordinates,
)
from christmas_tree.rpi.light_show import LightShow

pixels = neopixel.NeoPixel(
    getattr(board, GPIO_PIN),
    TOTAL_LEDS,
    auto_write=False,
    pixel_order=neopixel.RGB,
    brightness=PIXEL_BRIGHTNESS,
)

pixels.fill((0, 0, 0))
pixels.show()

@dataclass
class ServerState:
    pixels: object
    coords: Dict[int, Tuple[float, float, float]] = field(default_factory=dict)
    light_show: Optional[LightShow] = None
    debug_pending_cmd: Optional[Dict[str, Any]] = None
    debug_last_poll_ts: float = 0.0
    debug_runs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    debug_dir: Path = field(default_factory=lambda: Path("debug_scans"))

    def set_coords(self, new_coords: Dict[int, Tuple[float, float, float]]) -> None:
        self.coords = dict(new_coords)
        if self.light_show is None:
            self.light_show = LightShow(self.pixels, self.coords)
        else:
            self.light_show.update_coords(self.coords)


state = ServerState(pixels=pixels)
if not Path(PATH_SAVE).exists():
    print(f"Couldn't find {PATH_SAVE} - server will be started for the initial coordinate capturing")
else:
    state.set_coords(load_coordinates(PATH_SAVE))

app = Flask(__name__)
ASSET_VERSION = str(int(time.time()))


@app.route("/")
def home():
    return render_template("index.html", effects=effect_registry.get_display_names(), asset_v=ASSET_VERSION)


@app.route("/ping")
def ping():
    return "pong"


@app.route("/status")
def status():
    if state.light_show is None:
        return jsonify(
            {
                "selected_effects": [],
                "current_effect": None,
                "drawing": False,
                "ready": False,
            }
        )

    return jsonify({**state.light_show.get_status(), "ready": True})


@app.route("/coords")
def get_coords():
    if state.light_show is None:
        return jsonify({"error": f"{PATH_SAVE} not found"}), 503

    return jsonify({"coords": [[i, x, y, z] for i, (x, y, z) in state.coords.items()]})


@app.route("/draw", methods=["POST"])
def draw():
    if state.light_show is None:
        return jsonify({"error": f"{PATH_SAVE} not found"}), 503

    payload = request.get_json(silent=True) or {}

    if payload.get("clear"):
        state.light_show.stop(clear_pixels=True)
        return "", 204

    updates = payload.get("pixels")
    if not isinstance(updates, list):
        return jsonify({"error": "pixels must be a list of [id, r, g, b]"}), 400

    state.light_show.draw_pixels(updates)
    return "", 204


@app.route("/process", methods=["POST"])
def process_data():
    if state.light_show is None:
        return jsonify({"error": f"{PATH_SAVE} not found"}), 503

    payload = request.get_json(silent=True) or {}
    selected_effects = payload.get("selected_effects", [])
    if not isinstance(selected_effects, list):
        return jsonify({"error": "selected_effects must be a list"}), 400

    valid_names = set(effect_registry.get_display_names())
    unknown = [name for name in selected_effects if name not in valid_names]
    if unknown:
        return jsonify({"error": f"Unknown effect(s): {', '.join(unknown)}"}), 400

    state.light_show.show_effects(selected_effects)

    return jsonify({"message": "Received!", **state.light_show.get_status()})


@app.route("/fire/<int:led_id>", methods=["POST", "DELETE"])
def control(led_id):
    if request.method == "POST":
        pixels[led_id] = (84, 84, 84)
        pixels.show()

        return "", 204

    if request.method == "DELETE":
        pixels[led_id] = (0, 0, 0)
        pixels.show()

        return "", 204


@app.route("/clear", methods=["DELETE"])
def clear():
    pixels.fill((0, 0, 0))
    pixels.show()
    return "", 204


@app.route("/fill", methods=["POST"])
def fill():
    pixels.fill((16, 16, 16))
    pixels.show()

    return "", 204


@app.route("/scan/config")
def scan_config():
    mode = request.args.get("mode", "rg")
    if mode not in ("rg", "mono", "rgb"):
        mode = "rg"
    id_bits = num_id_bits(TOTAL_LEDS)
    return jsonify(
        {
            "total_leds": TOTAL_LEDS,
            "id_bits": id_bits,
            "parity_bits": hamming_parity_bits(id_bits),
            "hamming_cols": hamming_data_columns(id_bits),
            "code_bits": num_code_bits(TOTAL_LEDS),
            "mode": mode,
            "sequence": get_scan_sequence(TOTAL_LEDS, mode=mode),
        }
    )


_MONO_MASK_CACHE: Dict[Tuple[int, int], List[bool]] = {}


def _set_all_pixels(colors: List[Tuple[int, int, int]]) -> None:
    try:
        pixels[:] = colors
    except TypeError:
        for i, c in enumerate(colors):
            pixels[i] = c
    pixels.show()


@app.route("/scan/pattern", methods=["POST"])
def scan_pattern():
    payload = request.get_json(silent=True) or {}
    kind = payload.get("kind")

    if state.light_show is not None and state.light_show.is_running():
        state.light_show.stop(clear_pixels=False)

    brightness = payload.get("brightness", 180)
    try:
        brightness = max(10, min(255, int(brightness)))
    except (TypeError, ValueError):
        return jsonify({"error": "brightness must be an integer"}), 400

    # Zero-blue Warm RG avoids blue diffuse fog, AWB shifts, and 5V treetop voltage drop
    color_on = (brightness, max(10, min(255, int(round(brightness * 0.72)))), 0)
    color_off = (0, 0, 0)

    if kind == "off":
        pixels.fill(color_off)
        pixels.show()
        return "", 204

    if kind == "on":
        pixels.fill(color_on)
        pixels.show()
        return "", 204

    if kind == "bit":
        bit = payload.get("bit")
        value = payload.get("value")
        n_bits = num_code_bits(TOTAL_LEDS)
        if not isinstance(bit, int) or isinstance(bit, bool) or not (0 <= bit < n_bits):
            return jsonify({"error": f"bit must be an integer in 0..{n_bits - 1}"}), 400
        if not isinstance(value, int) or isinstance(value, bool) or value not in (0, 1):
            return jsonify({"error": "value must be 0 or 1"}), 400

        key = (bit, value)
        mask = _MONO_MASK_CACHE.get(key)
        if mask is None:
            mask = get_pattern_mask(TOTAL_LEDS, bit, value)
            _MONO_MASK_CACHE[key] = mask
        _set_all_pixels([color_on if is_lit else color_off for is_lit in mask])
        return "", 204

    if kind == "rg_bit":
        bits = payload.get("bits")
        value = payload.get("value")
        n_bits = num_code_bits(TOTAL_LEDS)
        if (
            not isinstance(bits, list)
            or not (1 <= len(bits) <= 2)
            or any(not isinstance(b, int) or isinstance(b, bool) or not (0 <= b < n_bits) for b in bits)
        ):
            return jsonify({"error": f"bits must be a list of 1..2 integers in 0..{n_bits - 1}"}), 400
        if not isinstance(value, int) or isinstance(value, bool) or value not in (0, 1):
            return jsonify({"error": "value must be 0 or 1"}), 400

        _set_all_pixels(get_rg_pattern_colors(TOTAL_LEDS, bits, value, brightness))
        return "", 204

    if kind == "rgb_bit":
        bits = payload.get("bits")
        value = payload.get("value")
        n_bits = num_code_bits(TOTAL_LEDS)
        if (
            not isinstance(bits, list)
            or not (1 <= len(bits) <= 3)
            or any(not isinstance(b, int) or isinstance(b, bool) or not (0 <= b < n_bits) for b in bits)
        ):
            return jsonify({"error": f"bits must be a list of 1..3 integers in 0..{n_bits - 1}"}), 400
        if not isinstance(value, int) or isinstance(value, bool) or value not in (0, 1):
            return jsonify({"error": "value must be 0 or 1"}), 400

        _set_all_pixels(get_rgb_pattern_colors(TOTAL_LEDS, bits, value, brightness))
        return "", 204

    if kind == "leds":
        colors = [color_off] * TOTAL_LEDS
        raw_colors = payload.get("colors")
        raw_ids = payload.get("ids")
        if isinstance(raw_colors, list):
            for entry in raw_colors:
                if not isinstance(entry, list) or len(entry) != 4:
                    continue
                led_id, r, g, b = entry
                if isinstance(led_id, int) and not isinstance(led_id, bool) and 0 <= led_id < TOTAL_LEDS:
                    colors[led_id] = (
                        max(0, min(255, int(r))),
                        max(0, min(255, int(g))),
                        max(0, min(255, int(b))),
                    )
        elif isinstance(raw_ids, list):
            raw_col = payload.get("color")
            if isinstance(raw_col, list) and len(raw_col) == 3:
                col = tuple(max(0, min(255, int(c))) for c in raw_col)
            else:
                col = color_on
            for led_id in raw_ids:
                if isinstance(led_id, int) and not isinstance(led_id, bool) and 0 <= led_id < TOTAL_LEDS:
                    colors[led_id] = col
        else:
            return jsonify({"error": "leds pattern requires 'ids' or 'colors' list"}), 400
        _set_all_pixels(colors)
        return "", 204

    return jsonify({"error": "kind must be 'off', 'on', 'bit', 'rg_bit', 'rgb_bit', or 'leds'"}), 400


def _backup_existing_coordinates(path: str) -> str | None:
    target = Path(path)
    if not target.exists():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = target.with_name(f"{target.stem}.backup.{stamp}{target.suffix}")
    shutil.copy2(target, backup)
    return str(backup)


@app.route("/scan/reconstruct", methods=["POST"])
def scan_reconstruct():
    payload = request.get_json(silent=True) or {}
    raw_views = payload.get("views")
    if not isinstance(raw_views, list) or len(raw_views) == 0:
        return jsonify({"error": "views must be a non-empty list"}), 400

    camera_views = []
    for idx, view in enumerate(raw_views):
        if not isinstance(view, dict):
            return jsonify({"error": f"view {idx} must be an object"}), 400
        width = view.get("width")
        height = view.get("height")
        raw_pts = view.get("points")
        if (
            not isinstance(width, (int, float))
            or not isinstance(height, (int, float))
            or width <= 0
            or height <= 0
            or not isinstance(raw_pts, list)
        ):
            return jsonify({"error": f"view {idx} must have positive width, height, and points list"}), 400

        pts = {}
        for entry in raw_pts:
            if not isinstance(entry, list) or len(entry) != 3:
                continue
            led_id, px, py = entry
            if not isinstance(led_id, int) or isinstance(led_id, bool) or not (0 <= led_id < TOTAL_LEDS):
                continue
            pts[led_id] = (float(px), float(py))

        focal = view.get("focal_length")
        camera_views.append(
            CameraView(
                width=int(width),
                height=int(height),
                points=pts,
                focal_length=float(focal) if isinstance(focal, (int, float)) and focal > 0 else None,
            )
        )

    try:
        result = reconstruct_3d(camera_views)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    should_save = bool(payload.get("save", False))
    backup_path = None
    if should_save:
        if not result.coords:
            return jsonify({"error": "No LED coordinates were reconstructed; refusing to overwrite"}), 400
        backup_path = _backup_existing_coordinates(PATH_SAVE)
        save_coordinates(PATH_SAVE, result.coords)
        state.set_coords(result.coords)

    return jsonify(
        {
            "saved": should_save,
            "backup_path": backup_path,
            "mapped_leds": len(result.coords),
            "total_leds": TOTAL_LEDS,
            "num_views_used": result.num_views_used,
            "num_views_total": result.num_views_total,
            "mean_reprojection_error_px": round(result.mean_reprojection_error_px, 3),
            "median_reprojection_error_px": round(result.median_reprojection_error_px, 3),
            "coords": [[i, x, y, z] for i, (x, y, z) in sorted(result.coords.items())],
            "camera_positions": [[x, y, z] for x, y, z in result.camera_positions],
        }
    )


def _safe_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(raw)).strip("._")
    return cleaned or "item"


@app.route("/scan/debug/status")
def scan_debug_status():
    now = time.time()
    age = round(now - state.debug_last_poll_ts, 2) if state.debug_last_poll_ts > 0 else None
    return jsonify(
        {
            "phone_connected": age is not None and age < 5.0,
            "seconds_since_poll": age,
            "pending_run_id": state.debug_pending_cmd["run_id"] if state.debug_pending_cmd else None,
            "runs": state.debug_runs,
        }
    )


@app.route("/scan/debug/trigger", methods=["POST"])
def scan_debug_trigger():
    payload = request.get_json(silent=True) or {}
    steps = payload.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        return jsonify({"error": "steps must be a non-empty list of {label, pattern}"}), 400

    run_id = _safe_token(payload.get("run_id") or time.strftime("run_%Y%m%d_%H%M%S"))
    run_dir = state.debug_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = {
        "run_id": run_id,
        "settle_ms": int(payload.get("settle_ms", 130)),
        "warmup_ms": int(payload.get("warmup_ms", 320)),
        "max_dim": int(payload.get("max_dim", 768)),
        "format": str(payload.get("format", "image/jpeg")),
        "quality": float(payload.get("quality", 0.92)),
        "turn_off": bool(payload.get("turn_off", True)),
        "steps": steps,
    }
    state.debug_pending_cmd = cmd
    state.debug_runs[run_id] = {
        "status": "queued",
        "num_steps": len(steps),
        "frames_uploaded": 0,
        "created_at": time.time(),
    }
    return jsonify({"run_id": run_id, "status": "queued", "num_steps": len(steps)})


@app.route("/scan/debug/command")
def scan_debug_command():
    state.debug_last_poll_ts = time.time()
    cmd = state.debug_pending_cmd
    if cmd is None:
        return jsonify({"command": None})
    state.debug_pending_cmd = None
    run_id = cmd["run_id"]
    if run_id in state.debug_runs:
        state.debug_runs[run_id]["status"] = "running"
    return jsonify({"command": cmd})


@app.route("/scan/debug/frame/<run_id>/<label>", methods=["POST"])
def scan_debug_upload_frame(run_id: str, label: str):
    safe_run = _safe_token(run_id)
    safe_label = _safe_token(label)
    run_dir = state.debug_dir / safe_run
    run_dir.mkdir(parents=True, exist_ok=True)

    ctype = (request.content_type or "").lower()
    ext = ".png" if "png" in ctype else ".jpg"
    filename = safe_label if safe_label.endswith((".jpg", ".jpeg", ".png")) else f"{safe_label}{ext}"
    out_path = run_dir / filename
    data = request.get_data()
    if not data:
        return jsonify({"error": "empty frame body"}), 400
    out_path.write_bytes(data)

    info = state.debug_runs.setdefault(safe_run, {"status": "running", "frames_uploaded": 0})
    info["frames_uploaded"] = info.get("frames_uploaded", 0) + 1
    return jsonify({"saved": filename, "bytes": len(data)})


@app.route("/scan/debug/finish/<run_id>", methods=["POST"])
def scan_debug_finish(run_id: str):
    safe_run = _safe_token(run_id)
    run_dir = state.debug_dir / safe_run
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = request.get_json(silent=True) or {}
    meta_path = run_dir / "meta.json"
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    info = state.debug_runs.setdefault(safe_run, {})
    info["status"] = payload.get("status", "done")
    if payload.get("error"):
        info["error"] = payload["error"]
    info["finished_at"] = time.time()
    return jsonify({"run_id": safe_run, "status": info["status"]})


@app.route("/scan/debug/run/<run_id>")
def scan_debug_get_run(run_id: str):
    safe_run = _safe_token(run_id)
    run_dir = state.debug_dir / safe_run
    if not run_dir.is_dir():
        return jsonify({"error": f"run '{safe_run}' not found"}), 404

    files = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    meta = None
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            meta = None
    return jsonify(
        {
            "run_id": safe_run,
            "state": state.debug_runs.get(safe_run),
            "files": files,
            "meta": meta,
        }
    )


@app.route("/scan/debug/run/<run_id>/bundle.tar.gz")
def scan_debug_download_bundle(run_id: str):
    safe_run = _safe_token(run_id)
    run_dir = state.debug_dir / safe_run
    if not run_dir.is_dir():
        return jsonify({"error": f"run '{safe_run}' not found"}), 404

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(run_dir.iterdir()):
            if p.is_file():
                tar.add(p, arcname=p.name)
    buf.seek(0)
    return Response(
        buf.getvalue(),
        mimetype="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="{safe_run}.tar.gz"'},
    )


@app.route("/scan/debug/run/<run_id>/<filename>")
def scan_debug_download_file(run_id: str, filename: str):
    safe_run = _safe_token(run_id)
    safe_file = _safe_token(filename)
    file_path = state.debug_dir / safe_run / safe_file
    if not file_path.is_file():
        return jsonify({"error": "file not found"}), 404
    return send_file(file_path.resolve())


def _get_ssl_context():
    if os.environ.get("DISABLE_HTTPS") == "1":
        return None
    cert_path = Path(os.environ.get("SSL_CERT_PATH", "certs/cert.pem"))
    key_path = Path(os.environ.get("SSL_KEY_PATH", "certs/key.pem"))
    if cert_path.is_file() and key_path.is_file():
        return (str(cert_path), str(key_path))
    return None


if __name__ == "__main__":
    ssl_context = _get_ssl_context()
    scheme = "https" if ssl_context else "http"
    print(f"Starting server on {scheme}://0.0.0.0:5000")
    try:
        app.run("0.0.0.0", port=5000, ssl_context=ssl_context)
    except KeyboardInterrupt:
        pass
    finally:
        kill_child_processes()
        pixels.fill((0, 0, 0))
        pixels.show()
