import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect


@effect(name="Snow")
def snow(pixels, coords):
    g = analyze_tree_geometry(coords)
    num_flakes = 10
    flake_size = max(0.11, 0.08 * g.y_span)
    flake_size_sq = flake_size * flake_size
    flake_speed = 0.28 * g.y_span
    layer_per_flake = 0.02 * g.y_span
    decay = 1.45
    flake_color = (160, 185, 255)
    snow_color = (110, 140, 255)

    def _new_flake(initial: bool = False):
        angle = float(np.random.uniform(0.0, 2.0 * math.pi))
        r_frac = float(np.sqrt(np.random.uniform(0.2, 1.0)))
        if initial:
            height = float(np.random.uniform(g.y_min, g.y_max))
        else:
            height = float(np.random.uniform(g.y_max, g.y_max + 0.25 * g.y_span))
        return [angle, r_frac, height]

    flakes = [_new_flake(initial=True) for _ in range(num_flakes)]
    level = g.y_min - 0.03 * g.y_span
    last = time.time()
    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        positions = []
        for k, flake in enumerate(flakes):
            flake[2] -= flake_speed * dt
            if flake[2] <= level:
                level += layer_per_flake
                flakes[k] = _new_flake(initial=False)
                flake = flakes[k]
            r = g.radius_at(flake[2]) * flake[1]
            positions.append((g.cx + r * math.cos(flake[0]), flake[2], g.cz + r * math.sin(flake[0])))

        if level >= g.y_max + 0.03 * g.y_span:
            level = g.y_min - 0.03 * g.y_span

        for i in coords:
            x, y, z = coords[i]
            if any((x - fx) ** 2 + (y - fy) ** 2 + (z - fz) ** 2 < flake_size_sq for fx, fy, fz in positions):
                pixels[i] = flake_color
            elif y < level:
                cover = min(1.0, (level - y) / 0.06)
                pixels[i] = (int(snow_color[0] * cover), int(snow_color[1] * cover), int(snow_color[2] * cover))
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
