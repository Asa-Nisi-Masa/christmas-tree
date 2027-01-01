import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect, random_color


@effect(name="Radiating spheres")
def radiating_spheres(pixels, coords):
    pts = np.array(list(coords.values()), dtype=np.float64)
    max_radius = float(np.max(np.sqrt(np.sum(pts * pts, axis=1)))) + 0.05
    cycle_seconds = 3.0

    decay = 1.01
    index = 0
    colors = (
        random_color(),
        random_color(),
    )

    start = time.time()
    while True:
        t = time.time() - start
        radius = (t / cycle_seconds) * max_radius
        r2 = radius * radius
        color = colors[index]

        for i in coords:
            x, y, z = coords[i]
            if x * x + y * y + z * z <= r2:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)

        if radius > max_radius:
            start = time.time()
            index = (index + 1) % len(colors)
