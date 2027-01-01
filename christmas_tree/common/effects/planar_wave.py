import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, random_color


@effect(name="Planar wave")
def planar_wave(pixels, coords):
    g = analyze_tree_geometry(coords)
    pts = g.inlier_pts

    def _construct_wave():
        normal = np.random.randn(3)
        norm = float(np.linalg.norm(normal))
        normal = normal / norm if norm > 1e-8 else np.array([0.0, 1.0, 0.0])
        proj = pts @ normal
        p_min, p_max = float(proj.min()), float(proj.max())
        span = max(p_max - p_min, 0.2)
        wave_width = 0.08 * span
        speed = 0.70 * span
        return (
            float(normal[0]),
            float(normal[1]),
            float(normal[2]),
            p_min,
            p_max + wave_width,
            wave_width,
            speed,
            random_color(),
        )

    decay = 1.4
    nx, ny, nz, pos, end_pos, wave_width, speed, color = _construct_wave()
    last = time.time()

    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        for i in coords:
            x, y, z = coords[i]
            proj_val = nx * x + ny * y + nz * z
            if abs(proj_val - pos) <= wave_width:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        pos += speed * dt
        time.sleep(0.01)

        if pos > end_pos:
            nx, ny, nz, pos, end_pos, wave_width, speed, color = _construct_wave()
