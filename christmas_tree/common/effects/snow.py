import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect


@effect(name="Snow")
def snow(pixels, coords):
    num_flakes = 8
    flake_size = 0.12
    flake_speed = 0.35
    layer_per_flake = 0.03
    decay = 1.5
    flake_color = (160, 185, 255)
    snow_color = (110, 140, 255)

    xs, ys, zs = np.array(list(coords.values())).T
    y_min, y_max = float(ys.min()), float(ys.max())
    lower_half = ys < 0.5 * (y_min + y_max)
    spread = float(np.percentile(np.hypot(xs, zs)[lower_half], 90)) if np.any(lower_half) else 0.5

    def _new_flake():
        angle = np.random.uniform(0, 2 * np.pi)
        radius = spread * np.sqrt(np.random.uniform(0, 0.8))
        height = np.random.uniform(y_max, y_max + 1.5)
        return [radius * np.cos(angle), height, radius * np.sin(angle)]

    flakes = [_new_flake() for _ in range(num_flakes)]
    level = y_min - 0.05
    last = time.time()
    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        for k, flake in enumerate(flakes):
            flake[1] -= flake_speed * dt
            if flake[1] <= level:
                level += layer_per_flake
                flakes[k] = _new_flake()

        if level >= y_max + 0.05:
            level = y_min - 0.05

        for i in coords:
            x, y, z = coords[i]
            if any((x - fx) ** 2 + (y - fy) ** 2 + (z - fz) ** 2 < flake_size**2 for fx, fy, fz in flakes):
                pixels[i] = flake_color
            elif y < level:
                cover = min(1, (level - y) / 0.06)
                pixels[i] = tuple(int(c * cover) for c in snow_color)
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
