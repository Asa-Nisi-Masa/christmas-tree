import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, effect, random_color


@effect(name="Rotating ring")
def rotating_ring(pixels, coords):
    g = analyze_tree_geometry(coords)
    cx, cy, cz = g.cx, g.y_mid, g.cz
    width = 0.05 * g.y_span
    omega = 2.2  # rad/s
    color = random_color()

    if np.random.uniform() > 0.5:
        axis = np.array([0.9, -0.7, -0.7], dtype=np.float64)
    else:
        axis = np.array([0.15, -0.37, -0.37], dtype=np.float64)
    axis /= np.linalg.norm(axis)

    last = time.time()
    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        theta = omega * dt
        c, s = math.cos(theta), math.sin(theta)
        # Incremental Rx -> Ry -> Rz rotation
        x0, y0, z0 = float(axis[0]), float(axis[1]), float(axis[2])
        y1, z1 = c * y0 - s * z0, s * y0 + c * z0
        x2, z2 = c * x0 + s * z1, -s * x0 + c * z1
        x3, y3 = c * x2 - s * y1, s * x2 + c * y1
        norm = math.sqrt(x3 * x3 + y3 * y3 + z2 * z2)
        if norm > 1e-9:
            ax, ay, az = x3 / norm, y3 / norm, z2 / norm
        else:
            ax, ay, az = x0, y0, z0
        axis[0], axis[1], axis[2] = ax, ay, az

        for i in coords:
            x, y, z = coords[i]
            if abs(ax * (x - cx) + ay * (y - cy) + az * (z - cz)) < width:
                pixels[i] = color
            else:
                pixels[i] = (0, 0, 0)

        pixels.show()
        time.sleep(0.01)
