import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect, random_color


@effect(name="Rain")
def rain(pixels, coords):
    xs, ys, zs = np.array(list(coords.values())).T
    y_min, y_max = float(ys.min()), float(ys.max())
    lower_half = ys < 0.5 * (y_min + y_max)
    spread = float(np.percentile(np.hypot(xs, zs)[lower_half], 85)) if np.any(lower_half) else 0.5

    def _new_drop():
        angle = np.random.uniform(0, 2 * np.pi)
        r = spread * np.sqrt(np.random.uniform(0, 1))
        return r * np.cos(angle), np.random.uniform(y_max, y_max + 1.0), r * np.sin(angle)

    xr1, yr1, zr1 = _new_drop()
    xr2, yr2, zr2 = _new_drop()
    xr3, yr3, zr3 = _new_drop()

    color = random_color()

    size = 0.15
    decay = 1.5
    v = 0.1

    while True:
        for i in coords:
            x, y, z = coords[i]

            dist2_1 = (x - xr1) ** 2 + (y - yr1) ** 2 + (z - zr1) ** 2
            dist2_2 = (x - xr2) ** 2 + (y - yr2) ** 2 + (z - zr2) ** 2
            dist2_3 = (x - xr3) ** 2 + (y - yr3) ** 2 + (z - zr3) ** 2
            if dist2_1 < size**2:
                pixels[i] = color
            elif dist2_2 < size**2:
                pixels[i] = color
            elif dist2_3 < size**2:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        yr1 -= v
        yr2 -= v
        yr3 -= v

        if yr1 < y_min:
            xr1, yr1, zr1 = _new_drop()
        if yr2 < y_min:
            xr2, yr2, zr2 = _new_drop()
        if yr3 < y_min:
            xr3, yr3, zr3 = _new_drop()

        pixels.show()
        time.sleep(0.01)
