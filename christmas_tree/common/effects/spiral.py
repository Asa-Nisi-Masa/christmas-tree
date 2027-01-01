import math
import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect, random_color


@effect(name="Spiral")
def spiral(pixels, coords):
    decay = 1.2
    omega = 7.5  # rad/s around trunk
    color = random_color()

    xs, ys, zs = np.array(list(coords.values())).T
    y_min, y_max = float(ys.min()), float(ys.max())
    y_span = max(y_max - y_min, 1e-6)
    y_mid = 0.5 * (y_min + y_max)
    y_amp = 0.45 * y_span
    lower_half = ys < y_mid
    base_radius = float(np.percentile(np.hypot(xs, zs)[lower_half], 90)) if np.any(lower_half) else 0.5
    width = max(0.16, 0.42 * base_radius)
    width_sq = width * width

    angle0 = float(np.random.uniform(0.0, 2.0 * math.pi))
    start = time.time()
    while True:
        t = time.time() - start

        height = y_mid + y_amp * math.sin(t)
        taper = max(0.2, (y_max - height) / y_span)
        radius = base_radius * taper
        angle = angle0 + omega * t
        px = radius * math.cos(angle)
        pz = radius * math.sin(angle)

        for i in coords:
            x, y, z = coords[i]
            dx = px - x
            dy = height - y
            dz = pz - z

            if dx * dx + dy * dy + dz * dz < width_sq:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
