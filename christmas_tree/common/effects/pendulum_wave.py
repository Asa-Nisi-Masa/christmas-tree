import math
import time

from christmas_tree.common.utils import analyze_tree_geometry, effect


def _band_color(u: float):
    """Smooth vertical jewel gradient (u in [0, 1]): warm gold -> coral -> magenta -> teal -> emerald."""
    stops = (
        (0.00, (255, 165, 10)),   # Warm Gold (base)
        (0.30, (245, 45, 25)),    # Coral Red
        (0.58, (215, 25, 110)),   # Vibrant Magenta
        (0.82, (0, 200, 115)),    # Turquoise
        (1.00, (40, 255, 75)),    # Emerald Tip
    )
    for k in range(len(stops) - 1):
        u0, c0 = stops[k]
        u1, c1 = stops[k + 1]
        if u <= u1:
            f = (u - u0) / max(u1 - u0, 1e-6)
            return (
                int(c0[0] + (c1[0] - c0[0]) * f),
                int(c0[1] + (c1[1] - c0[1]) * f),
                int(c0[2] + (c1[2] - c0[2]) * f),
            )
    return stops[-1][1]


@effect(name="Pendulum Wave")
def pendulum_wave(pixels, coords):
    """Physics pendulum wave: stacked altitude bands oscillate at linearly spaced frequencies,
    morphing from unison -> traveling S-wave -> braided double-helix -> chaos -> unison."""
    g = analyze_tree_geometry(coords)

    num_bands = 10
    # Complete re-synchronization cycle every 24 seconds:
    # Band k executes (base_cycles + k) full oscillations per cycle!
    cycle_seconds = 24.0
    base_cycles = 6.0
    two_pi = 2.0 * math.pi
    swing_amp = 0.55 * math.pi  # sweeps cleanly from left silhouette to right silhouette

    # Precompute each LED's band index, azimuth angle, and band color
    led_meta = []
    for i in coords:
        x, y, z = coords[i]
        h = (y - g.y_min) / g.y_span
        if h < -0.05 or h > 1.05:
            led_meta.append((i, -1, 0.0, (0, 0, 0)))
            continue
        hc = max(0.0, min(0.9999, h))
        band = int(hc * num_bands)
        # Azimuth centered around front (+z -> angle 0) so pendulums swing symmetrically left <-> right
        theta = math.atan2(x - g.cx, z - g.cz)
        col = _band_color(band / max(num_bands - 1, 1))
        led_meta.append((i, band, theta, col))

    band_omegas = [two_pi * (base_cycles + k) / cycle_seconds for k in range(num_bands)]
    # Crisp pendulum bobs (slightly wider near narrow tip so top bobs stay bold)
    band_sigmas = [0.30 + 0.16 * (k / max(num_bands - 1, 1)) for k in range(num_bands)]
    band_inv_2s2 = [1.0 / (2.0 * s * s) for s in band_sigmas]

    start = time.time()
    while True:
        t = time.time() - start

        # Current angular position of each band's pendulum bob
        bob_angles = [swing_amp * math.sin(w * t) for w in band_omegas]

        for i, band, theta, col in led_meta:
            if band < 0:
                pixels[i] = (0, 0, 0)
                continue

            # Shortest angular distance on the circle
            d = theta - bob_angles[band]
            if d > math.pi:
                d -= two_pi
            elif d < -math.pi:
                d += two_pi

            w = math.exp(-(d * d) * band_inv_2s2[band])
            if w < 0.07:
                pixels[i] = (0, 0, 0)
            else:
                pixels[i] = (int(col[0] * w), int(col[1] * w), int(col[2] * w))

        pixels.show()
        time.sleep(0.015)
