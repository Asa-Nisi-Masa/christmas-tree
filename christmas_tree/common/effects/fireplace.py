import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, effect


def _heat_to_hearth_rgb(heat: float):
    """Map heat in [0, 1] to a subtle, cozy zero-blue hearth fire palette."""
    if heat <= 0.05:
        return (0, 0, 0)
    if heat < 0.38:
        # Deep glowing coals -> soft hearth crimson
        u = (heat - 0.05) / 0.33
        return (int(125 * u), int(10 * u), 0)
    if heat < 0.76:
        # Warm hearth orange-red -> soft amber flame
        u = (heat - 0.38) / 0.38
        return (int(125 + 85 * u), int(10 + 62 * u), 0)
    # Soft warm golden-amber flame core (never blinding volcano white)
    u = min(1.0, (heat - 0.76) / 0.24)
    return (int(210 + 25 * u), int(72 + 58 * u), 0)


@effect(name="Fireplace")
def fireplace(pixels, coords):
    """Cozy, slow-licking 3D hearth fire at the base with gentle drifting embers."""
    g = analyze_tree_geometry(coords)

    led_meta = []
    for i in coords:
        x, y, z = coords[i]
        h = (y - g.y_min) / g.y_span
        theta = math.atan2(z - g.cz, x - g.cx)
        led_meta.append((i, x, y, z, h, theta))

    # A few subtle floating embers rising lazily into the dark upper branches
    num_sparks = 5
    spark_size_sq = (0.068 * g.y_span) ** 2

    def _new_spark(initial: bool = False):
        angle = float(np.random.uniform(0.0, 2.0 * math.pi))
        r_frac = float(np.sqrt(np.random.uniform(0.25, 0.95)))
        h = float(np.random.uniform(0.20, 0.92)) if initial else float(np.random.uniform(0.05, 0.18))
        speed = float(np.random.uniform(0.15, 0.26))
        swirl = float(np.random.uniform(-0.7, 0.7))
        return [angle, r_frac, h, speed, swirl]

    sparks = [_new_spark(initial=True) for _ in range(num_sparks)]

    start = time.time()
    last = start

    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now
        t = now - start

        spark_pts = []
        for k, sp in enumerate(sparks):
            sp[2] += sp[3] * dt
            sp[0] += sp[4] * dt
            if sp[2] > 0.98:
                sparks[k] = _new_spark(initial=False)
                sp = sparks[k]
            sy = g.y_min + sp[2] * g.y_span
            sr = g.radius_at(sy) * sp[1]
            # Gentle fade-in above flames and soft fade-out near top
            fade_out = max(0.0, 1.0 - max(0.0, sp[2] - 0.35) / 0.63)
            flicker = 0.75 + 0.25 * math.sin(4.5 * t + k * 2.1)
            spark_pts.append((g.cx + sr * math.cos(sp[0]), sy, g.cz + sr * math.sin(sp[0]), fade_out * flicker))

        # Slow, organic fireplace draft breathing
        draft = 0.94 + 0.06 * math.sin(0.9 * t) + 0.04 * math.sin(2.1 * t)

        for i, x, y, z, h, theta in led_meta:
            if h < -0.05:
                pixels[i] = (35, 4, 0)
                continue

            hc = max(0.0, min(1.0, h))
            # Slow, lazy multi-octave rising flame waves (3x calmer than volcano!)
            n1 = math.sin(2.0 * theta + 4.4 * hc - 1.75 * t)
            n2 = math.sin(3.0 * theta - 6.8 * hc + 2.45 * t + 1.1)
            n3 = math.sin(5.0 * theta + 9.5 * hc - 3.60 * t + 2.4)
            turb = 0.55 * n1 + 0.30 * n2 + 0.15 * n3  # in [-1, 1]

            # Grounded hearth flames licking gently up to ~40-56% of tree height
            flame_height = (0.42 + 0.15 * turb) * draft
            if hc < flame_height:
                # Smooth falloff from warm glowing bed at bottom to soft crimson tips
                heat = (1.0 - hc / max(flame_height, 0.15)) ** 1.35
                heat = min(1.0, heat * (0.85 + 0.18 * turb) + 0.14 * max(0.0, 1.0 - 4.0 * hc))
            else:
                heat = 0.0

            r, gr_c, b = _heat_to_hearth_rgb(heat)

            # Soft glowing amber embers drifting upward
            for sx, sy, sz, fade in spark_pts:
                if (x - sx) ** 2 + (y - sy) ** 2 + (z - sz) ** 2 < spark_size_sq:
                    sr_c = int(175 * fade)
                    sg_c = int(75 * fade)
                    if sr_c > r:
                        r = sr_c
                    if sg_c > gr_c:
                        gr_c = sg_c
                    break

            pixels[i] = (r, gr_c, b)

        pixels.show()
        time.sleep(0.02)
