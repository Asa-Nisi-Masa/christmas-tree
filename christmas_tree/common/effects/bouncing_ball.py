import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, decayed_color, effect, random_color


@effect(name="Bouncing ball")
def bouncing_ball(pixels, coords):
    g = analyze_tree_geometry(coords)
    gravity = 1.6 * g.y_span
    restitution = 0.84
    decay = 1.3
    size = min(0.28, max(0.18, 0.52 * g.base_radius))
    size_sq = size * size
    floor = g.y_min + 0.04 * g.y_span

    def _drop_ball():
        angle = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(0.45, 0.85) * g.base_radius * 2.0
        position = np.array([g.cx, g.y_max - 0.05 * g.y_span, g.cz], dtype=np.float64)
        velocity = np.array([speed * np.cos(angle), 0.0, speed * np.sin(angle)], dtype=np.float64)
        return position, velocity, random_color()

    position, velocity, color = _drop_ball()
    last = time.time()
    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now

        velocity[1] -= gravity * dt
        position += velocity * dt

        if position[1] < floor:
            position[1] = floor
            if abs(velocity[1]) < 0.25 * g.y_span:
                position, velocity, color = _drop_ball()
            else:
                velocity[1] = -velocity[1] * restitution

        dx_c = position[0] - g.cx
        dz_c = position[2] - g.cz
        r = float(np.hypot(dx_c, dz_c))
        allowed = g.radius_at(float(position[1]))
        if r > allowed and r > 1e-8:
            nx, nz = dx_c / r, dz_c / r
            outward = velocity[0] * nx + velocity[2] * nz
            if outward > 0:
                velocity[0] -= 1.9 * outward * nx
                velocity[2] -= 1.9 * outward * nz
            position[0] = g.cx + nx * allowed
            position[2] = g.cz + nz * allowed

        bx, by, bz = float(position[0]), float(position[1]), float(position[2])
        for i in coords:
            x, y, z = coords[i]
            if (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2 < size_sq:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
