import math
import time

from christmas_tree.common.utils import analyze_tree_geometry, effect


def _hsv_warm_rgb(hue: float, val: float):
    """Vivid HSV->RGB with blue capped at 120 for balanced WS2812 color."""
    h6 = (hue % 1.0) * 6.0
    sector = int(h6)
    f = h6 - sector
    q = 1.0 - f
    if sector == 0:
        r, g, b = 1.0, f, 0.0
    elif sector == 1:
        r, g, b = q, 1.0, 0.0
    elif sector == 2:
        r, g, b = 0.0, 1.0, f
    elif sector == 3:
        r, g, b = 0.0, q, 1.0
    elif sector == 4:
        r, g, b = f, 0.0, 1.0
    else:
        r, g, b = 1.0, 0.0, q
    return (int(255 * r * val), int(255 * g * val), int(120 * b * val))


@effect(name="Double Helix")
def double_helix(pixels, coords):
    """Two intertwined 3D DNA strands spiraling up the cone with glowing base-pair rungs."""
    g = analyze_tree_geometry(coords)

    # Precompute each LED's height fraction, relative xz, and expected cone radius
    led_meta = []
    for i in coords:
        x, y, z = coords[i]
        h = (y - g.y_min) / g.y_span
        dx = x - g.cx
        dz = z - g.cz
        rad_y = g.radius_at(y)
        led_meta.append((i, dx, dz, h, rad_y))

    turns = 2.4 * 2.0 * math.pi  # 2.4 full twists bottom-to-top
    omega = 2.2  # rad/s spin
    strand_sigma = max(0.14, 0.36 * g.base_radius)
    inv_2s2 = 1.0 / (2.0 * strand_sigma * strand_sigma)
    rung_count = 7
    rung_half_thick = 0.032

    start = time.time()
    while True:
        t = time.time() - start
        hue_a = (0.04 * t) % 1.0
        hue_b = (hue_a + 0.45) % 1.0
        col_a = _hsv_warm_rgb(hue_a, 1.0)
        col_b = _hsv_warm_rgb(hue_b, 1.0)

        for i, dx, dz, h, rad_y in led_meta:
            if h < -0.05 or h > 1.05:
                pixels[i] = (0, 0, 0)
                continue

            phase = turns * h - omega * t
            ca, sa = math.cos(phase), math.sin(phase)
            ax, az = rad_y * ca, rad_y * sa
            bx, bz = -ax, -az

            # Gaussian glow around Strand A and Strand B
            d2_a = (dx - ax) ** 2 + (dz - az) ** 2
            d2_b = (dx - bx) ** 2 + (dz - bz) ** 2
            wa = math.exp(-d2_a * inv_2s2)
            wb = math.exp(-d2_b * inv_2s2)

            # Check glowing horizontal base-pair rungs connecting A <-> B through the interior
            rung_phase = (h * rung_count) % 1.0
            rung_dist_y = abs(rung_phase - 0.5)
            wr = 0.0
            if rung_dist_y < rung_half_thick * rung_count:
                # Perpendicular distance to the line segment from (-ca, -sa) to (+ca, +sa)
                perp = abs(-sa * dx + ca * dz)
                along = abs(ca * dx + sa * dz)
                if along <= rad_y * 1.05:
                    wr = math.exp(-(perp * perp) / (2.0 * (0.09 * g.base_radius + 0.04) ** 2))
                    wr *= 1.0 - rung_dist_y / (rung_half_thick * rung_count)

            if wa < 0.08 and wb < 0.08 and wr < 0.12:
                pixels[i] = (0, 0, 0)
                continue

            r = int(col_a[0] * wa + col_b[0] * wb + 220 * wr)
            gr_c = int(col_a[1] * wa + col_b[1] * wb + 190 * wr)
            b = int(col_a[2] * wa + col_b[2] * wb + 65 * wr)
            pixels[i] = (min(255, r), min(255, gr_c), min(127, b))

        pixels.show()
        time.sleep(0.015)
