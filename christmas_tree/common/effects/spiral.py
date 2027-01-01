import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect, random_color


@effect(name="Spiral")
def spiral(pixels, coords):
    decay = 1.2
    theta = 0.4
    width = 0.25
    color = random_color()

    xs, ys, zs = np.array(list(coords.values())).T
    y_min, y_max = float(np.percentile(ys, 2)), float(np.percentile(ys, 98))
    y_mid = 0.5 * (y_min + y_max)
    y_amp = 0.45 * (y_max - y_min)
    lower_half = ys < y_mid
    base_radius = float(np.percentile(np.hypot(xs, zs)[lower_half], 90)) if np.any(lower_half) else 0.5

    vec = np.random.uniform(-1, 1, 2)
    vec = vec / np.linalg.norm(vec)
    R = np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ]
    )

    start = time.time()
    while True:
        t = time.time() - start

        height = y_mid + y_amp * np.sin(1 * t)
        taper = max(0.2, (y_max - height) / max(y_max - y_min, 1e-6))
        radius = base_radius * taper
        vec = R.dot(vec) / np.linalg.norm(vec)
        pos_xz = radius * vec
        for i in coords:
            x, y, z = coords[i]
            dx = pos_xz[0] - x
            dy = height - y
            dz = pos_xz[1] - z

            if dx * dx + dy * dy + dz * dz < width * width:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
