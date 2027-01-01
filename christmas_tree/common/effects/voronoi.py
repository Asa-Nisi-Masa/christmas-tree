import math
import time

from christmas_tree.common.utils import analyze_tree_geometry, effect

# Rich stained-glass jewel tones tuned for WS2812s (capped blue for true saturation)
_CELL_COLORS = (
    (235, 32, 18),   # Ruby
    (245, 165, 8),   # Amber Gold
    (12, 225, 70),   # Emerald
    (0, 185, 115),   # Arctic Teal
    (185, 22, 110),  # Amethyst Magenta
    (235, 85, 12),   # Tangerine Coral
)


@effect(name="Voronoi Cells")
def voronoi_cells(pixels, coords):
    """Living 3D Voronoi stained-glass tessellation with slowly orbiting jewel cells."""
    g = analyze_tree_geometry(coords)

    # Precompute LED coordinates relative to tree center
    led_meta = [(i, x - g.cx, y - g.y_mid, z - g.cz) for i, (x, y, z) in coords.items()]

    rx = g.base_radius * 0.85
    ry = g.y_span * 0.44
    rz = g.base_radius * 0.85
    # Crisp dark leaded-glass seam width between adjacent 3D Voronoi cells
    seam_width = 0.055 * g.y_span

    # 6 seeds moving along smooth, non-repeating 3D Lissajous orbits
    seed_params = (
        (0.31, 0.23, 0.19, 0.0, 0.7, 1.3),
        (0.27, 0.37, 0.23, 2.1, 1.9, 0.4),
        (0.21, 0.29, 0.33, 4.2, 3.1, 2.6),
        (0.35, 0.19, 0.27, 1.1, 4.7, 3.9),
        (0.24, 0.31, 0.21, 3.3, 0.2, 5.1),
        (0.29, 0.25, 0.31, 5.2, 2.5, 1.7),
    )

    start = time.time()
    while True:
        t = time.time() - start

        # Update the 6 3D Voronoi seed positions
        seeds = []
        for idx, (wx, wy, wz, px, py, pz) in enumerate(seed_params):
            sx = rx * math.sin(wx * t + px)
            sy = ry * math.sin(wy * t + py)
            sz = rz * math.cos(wz * t + pz)
            seeds.append((sx, sy, sz, _CELL_COLORS[idx]))

        for i, x, y, z in led_meta:
            d1_sq = 1e9
            d2_sq = 1e9
            best_col = _CELL_COLORS[0]

            for sx, sy, sz, col in seeds:
                dx = x - sx
                dy = y - sy
                dz = z - sz
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < d1_sq:
                    d2_sq = d1_sq
                    d1_sq = d2
                    best_col = col
                elif d2 < d2_sq:
                    d2_sq = d2

            # Distance to the nearest Voronoi cell boundary
            gap = math.sqrt(d2_sq) - math.sqrt(d1_sq)
            if gap < seam_width:
                # Smooth dark leaded-glass border separating facets
                shade = (gap / seam_width) ** 1.6
                pixels[i] = (
                    int(best_col[0] * shade),
                    int(best_col[1] * shade),
                    int(best_col[2] * shade),
                )
            else:
                # Subtle jewel brightness (slightly richer inside the facet)
                pixels[i] = (
                    int(best_col[0] * 0.85),
                    int(best_col[1] * 0.85),
                    int(best_col[2] * 0.85),
                )

        pixels.show()
        time.sleep(0.02)
