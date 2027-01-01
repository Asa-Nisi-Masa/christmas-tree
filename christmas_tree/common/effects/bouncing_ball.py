import time

import numpy as np

from christmas_tree.common.utils import decayed_color, effect, random_color


@effect(name="Bouncing ball")
def bouncing_ball(pixels, coords):
    gravity = 2.2
    restitution = 0.82
    decay = 1.3

    xs, ys, zs = np.array(list(coords.values())).T
    y_min, y_max = float(ys.min()), float(ys.max())
    lower_half = ys < 0.5 * (y_min + y_max)
    base_radius = float(np.percentile(np.hypot(xs, zs)[lower_half], 90)) if np.any(lower_half) else 0.5
    size = min(0.28, max(0.18, 0.48 * base_radius))
    size_sq = size * size
    floor = y_min + 0.05

    def _radius_at(y):
        return max(base_radius * (y_max - y) / (y_max - y_min), 0.15)

    def _drop_ball():
        angle = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(0.5, 0.9)
        position = np.array([0.0, y_max - 0.1, 0.0])
        velocity = np.array([speed * np.cos(angle), 0.0, speed * np.sin(angle)])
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
            if abs(velocity[1]) < 0.45:
                position, velocity, color = _drop_ball()
            else:
                velocity[1] = -velocity[1] * restitution

        r = np.hypot(position[0], position[2])
        allowed = _radius_at(position[1])
        if r > allowed:
            normal = np.array([position[0], 0.0, position[2]]) / r
            outward = velocity.dot(normal)
            if outward > 0:
                velocity -= 1.9 * outward * normal
            position[0], position[2] = normal[0] * allowed, normal[2] * allowed

        bx, by, bz = float(position[0]), float(position[1]), float(position[2])
        for i in coords:
            x, y, z = coords[i]
            if (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2 < size_sq:
                pixels[i] = color
            else:
                pixels[i] = decayed_color(pixels[i], decay)

        pixels.show()
        time.sleep(0.01)
