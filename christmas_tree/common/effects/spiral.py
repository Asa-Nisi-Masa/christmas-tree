import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, random_color


@effect(name="Spiral")
def spiral(pixels, coords):
    g = analyze_tree_geometry(coords)
    decay = 1.18
    omega = 7.5  # rad/s around trunk
    color = random_color()

    y_amp = 0.46 * g.y_span
    width = max(0.18, 0.48 * g.base_radius)
    width_sq = width * width

    angle0 = float(np.random.uniform(0.0, 2.0 * math.pi))
    start = time.time()
    while True:
        t = time.time() - start

        height = g.y_mid + y_amp * math.sin(t)
        radius = g.radius_at(height)
        angle = angle0 + omega * t
        px = g.cx + radius * math.cos(angle)
        pz = g.cz + radius * math.sin(angle)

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
