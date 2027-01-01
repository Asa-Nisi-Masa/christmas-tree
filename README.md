# christmas-tree

This is a project implementing controllable Christmas lights. Inspired by Matt Parker
(<https://www.youtube.com/watch?v=TvlpIojusBE>), this repo includes code to measure the 3D coordinates of the addressable
RGB LED Christmas lights and to display various effects using the calculated coordinates.

In this repo, you can find code that allows you to:

- capture and calculate the 3D coordinates of each LED
- run effect simulations - this way, even before you hook up the lights, you can start developing effects in advance
- run the actual effects using a Raspberry Pi

<img src="./assets/colored_wave.gif" width="150" height="auto"/> <img src="./assets/expanding_sphere.gif" width="150" height="auto"/> <img src="./assets/planar_wave.gif" width="150" height="auto"/>

<img src="./assets/rain.gif" width="150" height="auto"/> <img src="./assets/rotating_quadrants.gif" width="150" height="auto"/> <img src="./assets/xz_wedge.gif" width="150" height="auto"/>

# Table of Contents
- [Setup](#setup)
    - [Settings](#settings)
    - [Wiring](#wiring)
- [3D Coordinate Capturing/Calculation](#3d-coordinate-capturing-and-calculation)
    - [Theory](#theory)
    - [Practice](#practice)
    - [Capturing the Images](#capturing-the-images)
    - [Calculating the 3D Coordinates](#calculating-the-3d-coordinates)
- [Writing Effects](#writing-effects)
    - [Static Effects](#static-effects)
- [Running Effects](#running-effects)
- [Running the Server](#running-the-server)
    - [Starting the Server on Boot](#starting-the-server-on-boot)
- [Simulating Effects](#simulating-effects)


## Setup

The project uses [uv](https://docs.astral.sh/uv/) for dependency management. The dependencies are
split into three groups:

- `camera` - dependencies related to capturing the LEDs and saving them as frames for later post-processing
- `calculations` - dependencies related to computing the 3D LED coordinates from the captured images, as well as running
effect simulations
- `rpi` - dependencies related to displaying the effects using the Raspberry Pi ('prod' usage)

To install a specific dependency group run `uv sync --group <group>`. For example, to install the dependencies for capturing the LEDs
as frames, run `uv sync --group camera`. You can also pass the group straight to `uv run`, e.g. `uv run --group camera ...`

For Raspberry Pi, you might have to install dependencies with `sudo`. For this, you can use the `requirements.txt` file under `christmas_tree/rpi`.
You might have to run `sudo pip install` with the `--break-system-packages` flag.

### Settings

A global settings module can be found at `christmas_tree.common.settings` - update the number LEDs and the (local) IP of your
Raspberry Pi (if you want to run the server) inside there.

### Wiring

See my wiring in the sketch below. What's important is to not power the LEDs from the Raspberry Pi but to have a dedicated power supply.
Also, I had to power the LED chain in multiple places for the LED brightness/color not to fall off too much due to internal resistance.

I used the `D21` GPIO pin (physical pin 40) for the LED data channel. Make sure the Pi's GND is connected to the LED chain's GND,
otherwise the data signal has no reference, if that does not work for you try the other pins.

<img src="./assets/circuit.png" width="310" height="auto"/>

## 3D Coordinate Capturing and Calculation

There are two ways to map the 3D coordinates of your LEDs:

1. **Smartphone Web Scanner (Recommended)** — handheld, arbitrary viewpoints right from your phone browser (`Scan` tab). No laptop webcam or rotating the tree required.
2. **Legacy Laptop Webcam Method** — rotating the tree in 45° steps in front of a fixed webcam.

### Smartphone Web Scanner (Recommended)

Modern mobile browsers require HTTPS for rear-camera access (`getUserMedia`). Generate a local self-signed certificate once on the Raspberry Pi from the repo root:

```bash
./setup_https.sh
```

Restart the server (`sudo systemctl restart christmas-tree`, or `sudo python3 -m christmas_tree.rpi.server`) and open `https://<pi-ip>:5000/` on your phone (accept the self-signed certificate warning once).

Open the **Scan** tab:
1. Point your phone at the tree and tap **Scan View**. The tree flashes a fast **zero-blue RG 2-Bit `(14, 9)` Extended Hamming** pattern (~16 frames, ~3.5 seconds for 500 LEDs) and decodes LED positions directly in the browser with per-frame handheld stabilization.
2. Tap **Keep View**, walk around to a different angle, and repeat for **3–5 viewpoints** around the tree.
3. Tap **Preview 3D Map** to inspect the pure-NumPy Structure-from-Motion reconstruction (with automatic trunk-axis centering, focal-length calibration, and 3D outlier filtering), then **Save & Activate**.
   - Any existing `coordinates.csv` on the Pi is automatically backed up to `coordinates.backup.YYYYMMDD_HHMMSS.csv` before saving and hot-reloading.
   - Coordinates are canonically aligned (`+y` up, trunk centered at `x=0, z=0`) with vertical height scaled to `y ∈ [-1, 1]` and true 1:1 physical horizontal proportions.

*(Tip: append `?debug=1` to the URL to reveal the Remote Lab auto-capture toggle for scripted experiments.)*

### Legacy Laptop Webcam Method

#### Theory

To get a good approximation of the LED coordinates we repeat the image capturing from multiple angles. If, for each LED, we
capture the LED from `N` different angles, and measure where in each frame the LED appears, we can approximate the LED's
x, y and z coordinates with:

```math
x = \frac{1}{N}\sum_{n=1}^{N} u_n\dot\cos\Theta_n
```
```math
y = \frac{1}{N}\sum_{n=1}^{N} v_n
```
```math
z = \frac{1}{N}\sum_{n=1}^{N} u_n\dot\sin\Theta_n
```

here, $\Theta$ is the angle at which an LED was captured, $u$ is the horizontal and $v$ is the vertical coordinate of the LED
as it appears in the frame. Note that $u$ and $v$ should be in the real number (not pixel) space, where the origin is the center
of the frame (as opposed to the top-left or bottom-right corner as is usual in computer graphics).

### Practice

What worked in my case is setting up the camera (laptop) in one place and adding eight markers around the base of the
Christmas tree in 45 degree increments. This way you can capture the LEDs from 8 positions (N, W, S, E, NW, SW, SE, NE)
by rotating the tree.

### Capturing the Images

With the Christmas lights on the tree and camera set up, calibrate/tilt the camera so that the center of the frame aligns
with the center of the tree:

```bash
uv run --group camera python -m christmas_tree.camera.calibrate
```

Start the server on your Raspberry Pi with

```bash
sudo python3 -m christmas_tree.rpi.server
```

and update the Pi's local network IP in the `christmas_tree.camera.capture_frames` module.

When ready, turn off the lights and capture the first set of images for the angle of 0 degrees (using your laptop/webcam driver):

```bash
uv run --group camera python -m christmas_tree.camera.capture_frames 0
```

Rotate the tree by X degrees (from the initial orientation) and repeat the same:

```bash
uv run --group camera python -m christmas_tree.camera.capture_frames X
```

Repeat the process for multiple angles (in my case 0, 45, 90, ..., 315) worked quite well.

### Calculating the 3D Coordinates

Calculate the coordinates from the frames captured with

```bash
uv run --group calculations python -m christmas_tree.calculations.compute_coords
```

The script will inform you if there are any LEDs whose positions could not be determined. If that happens, play around
with the parameters at the top of the script.
A few 'bad' LEDs usually won't be noticeable.

The script will generate a `coordinates.csv` file at the root of the repo.

## Writing Effects

Effects are Python functions decorated with an `@effect` decorator. The decorator accepts an optional effect name (for displaying in the web UI).

The effect functions should accept two parameters - `pixels` and `coords`. The `pixels` arguments is the `neopixel.NeoPixel` object and holds the RGB values of every LED - `i`-th LED's color is `pixels[i]`. `coords` are the coordinates of the LEDs as a `dict` - the `i`-th LED's `(x, y, z)` coordinates are `coords[i]`.

Here is an example effect which creates a sphere expanding and shrinking continuously.

```python
@effect(name="Expanding/shrinking sphere")
def expanding_ball(pixels, coords):
    color = np.random.randint(0, 256, 3)
    start = time.time()
    while True:
        t = time.time() - start
        radius = np.abs(np.sin(t))

        for i in coords:
            x, y, z = coords[i]
            if x**2 + y**2 + z**2 <= radius**2:
                pixels[i] = tuple(color)
            else:
                pixels[i] = (0, 0, 0)

        pixels.show()
        time.sleep(0.01)
```

### Static Effects

Due to implementation reasons, effects that don't have an infinite loop running, should have a blocking call inside them. See examples, e.g. `christmas_tree.common.effects.ua_flag`.

## Running Effects

Effects can be run from a script with, for example:

```python
import board
import neopixel

from christmas_tree.common.effects.double_helix import double_helix
from christmas_tree.common.utils import load_coordinates

pixels = neopixel.NeoPixel(board.D21, 50, auto_write=False, pixel_order=neopixel.RGB, brightness=0.2)

coords = load_coordinates("coordinates.csv")

pixels.fill((0, 0, 0))
pixels.show()

double_helix(pixels, coords)
```

or by making requests to a web server. A Flask server is included which allows you to
select one or more effect to be displayed. If one effect is selected, it will run indefinitely. If multiple effects are
selected, they will be cycled-through indefinitely, with each of them being shown for some duration (see [Running the server](#running-the-server) below).

## Running the Server

On your Raspberry Pi, run

```bash
sudo python3 -m christmas_tree.rpi.server
```

then visit `http://<pi-ip>:5000/` on your phone or computer to select effects, draw patterns on the tree in real time, or turn the lights off.

### Starting the Server on Boot

To have the server start whenever the Pi boots (and restart if it crashes), run once from the repo root:

```bash
./setup_autostart.sh
```

This installs and starts a `christmas-tree` systemd service. Follow the logs with `journalctl -u christmas-tree -f`,
and remove the service with `./setup_autostart.sh --uninstall`.

## Simulating Effects

<img src="./assets/tree.gif" width="200" height="400"/> <img src="./assets//simulation.gif" width="300" height="400"/> 

Effect simulation can be useful if you don't have the Christmas lights set up yet but want to start working on the effects.
This repo provides a way to simulate the effects by utilizing Three.js bindings for Python.

Effects written for the simulated lights can be used as-is with the real lights.

See an example here: <https://github.com/Asa-Nisi-Masa/christmas-tree/blob/master/christmas_tree/calculations/simulation.ipynb>
