import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, random_color


@effect(name="Radiating spheres")
def radiating_spheres(pixels, coords):
    g = analyze_tree_geometry(coords)
    cx, cy, cz = g.cx, g.y_mid, g.cz
    dists = np.sqrt(np.sum((g.inlier_pts - np.array([cx, cy, cz])) ** 2, axis=1))
    max_radius = max(float(np.max(dists)) + 0.05, 0.5)
    shell_width = 0.14 * max_radius
    cycle_seconds = 2.4
    decay = 1.18
    color = random_color()

    start = time.time()
    while True:
        t = time.time() - start
        radius = (t / cycle_seconds) * (max_radius + shell_width)

        for i in coords:
            x, y, z = coords[i]
            d = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
            if abs(d - radius) <= shell_width:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)

        if radius > max_radius + shell_width:
            start = time.time()
            color = random_color()
