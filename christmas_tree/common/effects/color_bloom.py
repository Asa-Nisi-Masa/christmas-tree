import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, random_color


@effect(name="Color Bloom")
def color_bloom(pixels, coords):
    g = analyze_tree_geometry(coords)
    pts = g.inlier_pts

    def _new_bloom():
        center = pts[np.random.randint(len(pts))]
        dists = np.sqrt(np.sum((pts - center) ** 2, axis=1))
        max_r = max(float(np.max(dists)) + 0.1, 0.5)
        speed = max_r / 1.4
        return float(center[0]), float(center[1]), float(center[2]), max_r, speed, random_color()

    cx, cy, cz, max_radius, expansion_speed, bloom_color = _new_bloom()
    decay = 1.05
    bloom_radius = 0.0
    last = time.time()

    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        bloom_radius += expansion_speed * dt
        r_sq = bloom_radius * bloom_radius
        br, bg, bb = bloom_color

        for i in coords:
            x, y, z = coords[i]
            d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
            if d2 < r_sq and bloom_radius > 1e-6:
                scale = max(0.0, 1.0 - math.sqrt(d2) / bloom_radius)
                pixels[i] = (int(br * scale), int(bg * scale), int(bb * scale))
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        if bloom_radius > max_radius:
            cx, cy, cz, max_radius, expansion_speed, bloom_color = _new_bloom()
            bloom_radius = 0.0

        pixels.show()
        time.sleep(0.01)
