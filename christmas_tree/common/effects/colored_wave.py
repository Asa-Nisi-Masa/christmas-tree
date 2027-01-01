import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, effect, mix


@effect(name="Colored wave")
def colored_wave(pixels, coords):
    red = (255, 0, 0)
    green = (0, 255, 0)
    blue = (0, 0, 255)

    g = analyze_tree_geometry(coords)
    pts = g.inlier_pts
    wave_dir = np.array([-1.0, -1.0, 0.0], dtype=np.float64)
    wave_dir /= np.linalg.norm(wave_dir)
    proj = pts @ wave_dir
    span = max(float(proj.max() - proj.min()), 0.5)

    # ~1.25 full rainbow cycles across the tree's diagonal span
    spatial_k = (1.25 / span) * 2.0 * math.pi
    angular_v = 0.45 * 2.0 * math.pi
    wx, wy, wz = float(wave_dir[0]), float(wave_dir[1]), float(wave_dir[2])

    start = time.time()
    while True:
        phase = angular_v * (time.time() - start)
        for i in coords:
            x, y, z = coords[i]
            F = math.sin(spatial_k * (wx * x + wy * y + wz * z) - phase)

            if F < -1.0 / 3.0:
                color = mix(red, green, F * 1.5 + 1.5)
            elif F < 1.0 / 3.0:
                color = mix(green, blue, F * 1.5 + 0.5)
            else:
                color = mix(blue, red, F * 1.5 - 0.5)

            pixels[i] = color

        pixels.show()
        time.sleep(0.01)
