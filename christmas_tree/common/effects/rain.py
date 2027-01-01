import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, random_color


@effect(name="Rain")
def rain(pixels, coords):
    g = analyze_tree_geometry(coords)
    num_drops = 6
    size = max(0.11, 0.085 * g.y_span)
    size_sq = size * size
    decay = 1.45
    fall_speed = 1.2 * g.y_span
    color = random_color()

    def _new_drop(initial: bool = False):
        angle = float(np.random.uniform(0.0, 2.0 * math.pi))
        r_frac = float(np.sqrt(np.random.uniform(0.25, 1.0)))
        if initial:
            y = float(np.random.uniform(g.y_min, g.y_max))
        else:
            y = float(np.random.uniform(g.y_max, g.y_max + 0.15 * g.y_span))
        return [angle, r_frac, y]

    drops = [_new_drop(initial=True) for _ in range(num_drops)]
    last = time.time()

    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        dy = fall_speed * dt
        positions = []
        for k, drop in enumerate(drops):
            drop[2] -= dy
            if drop[2] < g.y_min:
                drops[k] = _new_drop(initial=False)
                drop = drops[k]
            r = g.radius_at(drop[2]) * drop[1]
            positions.append((g.cx + r * math.cos(drop[0]), drop[2], g.cz + r * math.sin(drop[0])))

        for i in coords:
            x, y, z = coords[i]
            if any((x - dx) ** 2 + (y - dy_p) ** 2 + (z - dz) ** 2 < size_sq for dx, dy_p, dz in positions):
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
