import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect, random_color


@effect(name="Rain")
def rain(pixels, coords):
    xs, ys, zs = np.array(list(coords.values())).T
    y_min, y_max = float(ys.min()), float(ys.max())
    y_span = max(y_max - y_min, 0.5)
    lower_half = ys < 0.5 * (y_min + y_max)
    spread = float(np.percentile(np.hypot(xs, zs)[lower_half], 85)) if np.any(lower_half) else 0.5

    def _new_drop():
        angle = np.random.uniform(0, 2 * np.pi)
        r = spread * np.sqrt(np.random.uniform(0, 1))
        return float(r * np.cos(angle)), float(np.random.uniform(y_max, y_max + 0.5 * y_span)), float(r * np.sin(angle))

    xr1, yr1, zr1 = _new_drop()
    xr2, yr2, zr2 = _new_drop()
    xr3, yr3, zr3 = _new_drop()

    color = random_color()

    size = 0.075 * y_span
    size_sq = size * size
    decay = 1.5
    fall_speed = 1.4 * y_span
    last = time.time()

    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        for i in coords:
            x, y, z = coords[i]

            if (
                (x - xr1) ** 2 + (y - yr1) ** 2 + (z - zr1) ** 2 < size_sq
                or (x - xr2) ** 2 + (y - yr2) ** 2 + (z - zr2) ** 2 < size_sq
                or (x - xr3) ** 2 + (y - yr3) ** 2 + (z - zr3) ** 2 < size_sq
            ):
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        dy = fall_speed * dt
        yr1 -= dy
        yr2 -= dy
        yr3 -= dy

        if yr1 < y_min:
            xr1, yr1, zr1 = _new_drop()
        if yr2 < y_min:
            xr2, yr2, zr2 = _new_drop()
        if yr3 < y_min:
            xr3, yr3, zr3 = _new_drop()

        pixels.show()
        time.sleep(0.01)
