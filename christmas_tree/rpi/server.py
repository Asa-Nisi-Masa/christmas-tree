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
from christmas_tree.common.utils import load_coordinates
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

light_show = None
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
                "brightness": float(pixels.brightness),
                "ready": False,
            }
        )

    return jsonify({**light_show.get_status(), "ready": True})


@app.route("/process", methods=["POST"])
def process_data():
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

    light_show.show_effects(selected_effects)

    return jsonify({"message": "Received!", **light_show.get_status()})


@app.route("/brightness", methods=["POST"])
def set_brightness():
    payload = request.get_json(silent=True) or {}
    brightness = payload.get("brightness")
    try:
        brightness = float(brightness)
    except (TypeError, ValueError):
        return jsonify({"error": "brightness must be a number between 0 and 1"}), 400

    if not (0.0 <= brightness <= 1.0):
        return jsonify({"error": "brightness must be between 0 and 1"}), 400

    if light_show is not None:
        light_show.set_brightness(brightness)
    else:
        pixels.brightness = brightness

    return jsonify({"brightness": float(pixels.brightness)})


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
        pixels.fill((0, 0, 0))
        pixels.show()
