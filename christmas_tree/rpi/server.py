import threading
from pathlib import Path

import board
import neopixel
from flask import Flask, jsonify, render_template, request

from christmas_tree.common import effect_registry
from christmas_tree.common.settings import (
    GPIO_PIN,
    PATH_SAVE,
    PIXEL_BRIGHTNESS,
    TOTAL_LEDS,
)
from christmas_tree.common.utils import kill_child_processes, load_coordinates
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

coords = {}
light_show = None
is_drawing = False
pixels_lock = threading.Lock()
if not Path(PATH_SAVE).exists():
    print(f"Couldn't find {PATH_SAVE} - server will be started for the initial coordinate capturing")
else:
    coords = load_coordinates(PATH_SAVE)
    light_show = LightShow(pixels, coords)

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html", effects=effect_registry.get_display_names())


@app.route("/ping")
def ping():
    return "pong"


@app.route("/status")
def status():
    if light_show is None:
        return jsonify(
            {
                "selected_effects": [],
                "current_effect": None,
                "drawing": False,
                "ready": False,
            }
        )

    return jsonify({**light_show.get_status(), "drawing": is_drawing, "ready": True})


@app.route("/coords")
def get_coords():
    if light_show is None:
        return jsonify({"error": f"{PATH_SAVE} not found"}), 503

    return jsonify({"coords": [[i, x, y, z] for i, (x, y, z) in coords.items()]})


@app.route("/draw", methods=["POST"])
def draw():
    global is_drawing

    if light_show is None:
        return jsonify({"error": f"{PATH_SAVE} not found"}), 503

    payload = request.get_json(silent=True) or {}

    if payload.get("clear"):
        with pixels_lock:
            light_show.stop(clear_pixels=True)
            is_drawing = False
        return "", 204

    updates = payload.get("pixels")
    if not isinstance(updates, list):
        return jsonify({"error": "pixels must be a list of [id, r, g, b]"}), 400

    with pixels_lock:
        if light_show.is_running():
            light_show.stop(clear_pixels=True)

        for entry in updates:
            if not isinstance(entry, list) or len(entry) != 4:
                continue
            led_id, r, g, b = entry
            if not isinstance(led_id, int) or not (0 <= led_id < TOTAL_LEDS):
                continue
            pixels[led_id] = (
                max(0, min(255, int(r))),
                max(0, min(255, int(g))),
                max(0, min(255, int(b))),
            )

        pixels.show()
        is_drawing = True
    return "", 204


@app.route("/process", methods=["POST"])
def process_data():
    global is_drawing

    if light_show is None:
        return jsonify({"error": f"{PATH_SAVE} not found"}), 503

    payload = request.get_json(silent=True) or {}
    selected_effects = payload.get("selected_effects", [])
    if not isinstance(selected_effects, list):
        return jsonify({"error": "selected_effects must be a list"}), 400

    valid_names = set(effect_registry.get_display_names())
    unknown = [name for name in selected_effects if name not in valid_names]
    if unknown:
        return jsonify({"error": f"Unknown effect(s): {', '.join(unknown)}"}), 400

    is_drawing = False
    light_show.show_effects(selected_effects)

    return jsonify({"message": "Received!", **light_show.get_status(), "drawing": False})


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


if __name__ == "__main__":
    try:
        app.run("0.0.0.0", port=5000)
    except KeyboardInterrupt:
        pass
    finally:
        kill_child_processes()
        pixels.fill((0, 0, 0))
        pixels.show()
