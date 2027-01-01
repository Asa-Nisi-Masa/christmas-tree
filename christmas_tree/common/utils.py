import os
import signal
import time
from dataclasses import dataclass
from functools import wraps
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import psutil


def decayed_color(color: Tuple[int], decay: float) -> Tuple[int]:
    return tuple(int(c / decay) for c in color)


def random_color() -> Tuple[int, int, int]:
    r = int(np.random.randint(0, 256))
    g = int(np.random.randint(0, 256))
    # Cap blue component to avoid a visual bias towards whiteish-blueish colors
    b = int(np.random.randint(0, 128))
    peak = max(r, g, b)
    if peak < 180:
        if peak == 0:
            r = 255
        else:
            scale = 230.0 / peak
            r = min(255, int(r * scale))
            g = min(255, int(g * scale))
            b = min(127, int(b * scale))
    return (r, g, b)


def mix(color1: Tuple[int], color2: Tuple[int], u: float) -> Tuple[int]:
    return (
        int((1 - u) * color1[0] + u * color2[0]),
        int((1 - u) * color1[1] + u * color2[1]),
        int((1 - u) * color1[2] + u * color2[2]),
    )


def effect(_func: Optional[Callable] = None, *, name: Optional[str] = None):
    def decorator(func):
        @wraps(func)
        def _wrapped(*args, **kwargs):
            return func(*args, **kwargs)

        _wrapped.is_effect = True
        _wrapped.name = name
        return _wrapped

    if callable(_func):
        return decorator(_func)

    return decorator


def block_execution():
    # need to have a way to block execution because
    # the effect's duration and its interruption
    # is handled from 'outside'
    time.sleep(10**6)


def load_coordinates(path: str) -> Dict[int, Tuple[float]]:
    with open(path, "r") as file:
        raw = file.read().splitlines()

    coords = {}
    for line in raw:
        if not line.strip():
            continue
        i, x, y, z = line.split(", ")
        i = int(i)
        x = float(x)
        y = float(y)
        z = float(z)

        coords[i] = (x, y, z)

    return coords


def save_coordinates(path: str, coords: Dict[int, Tuple[float, float, float]]) -> None:
    """Atomically write LED coordinates to `path` in the repository's CSV format."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as file:
        for i in sorted(coords):
            x, y, z = coords[i]
            file.write(f"{i}, {x}, {y}, {z}\n")
    os.replace(tmp_path, path)


@dataclass(frozen=True)
class TreeGeometry:
    """Universal, gap-robust geometric bounds and radial profile for any LED tree."""

    y_min: float
    y_max: float
    y_mid: float
    y_span: float
    cx: float
    cz: float
    base_radius: float
    top_radius: float
    inlier_pts: np.ndarray

    def radius_at(self, y: float) -> float:
        t = (y - self.y_min) / max(self.y_span, 1e-6)
        t = max(0.0, min(1.0, t))
        return self.base_radius * (1.0 - t) + self.top_radius * t


def analyze_tree_geometry(coords: Dict[int, Tuple[float, float, float]]) -> TreeGeometry:
    """Derive clean tree bounds & cone profile from `coords`.

    Detects and skips isolated vertical gaps at the extreme bottom/top (e.g., a
    few LEDs on a floor power-cord loop below the stand) while preserving exact
    bounds — including the sharp pointed treetop — on normal trees.
    """
    pts = np.array(list(coords.values()), dtype=np.float64)
    ys = pts[:, 1]
    ys_sorted = np.sort(ys)
    raw_span = max(float(ys_sorted[-1] - ys_sorted[0]), 1e-6)

    y_min = float(ys_sorted[0])
    y_max = float(ys_sorted[-1])
    if len(ys_sorted) >= 20:
        gap_thresh = 0.12 * raw_span
        n_low = max(1, int(0.05 * len(ys_sorted)))
        low_gaps = np.diff(ys_sorted[: n_low + 1])
        big_low = np.flatnonzero(low_gaps > gap_thresh)
        if big_low.size > 0:
            y_min = float(ys_sorted[int(big_low[-1]) + 1])

        n_high = max(1, int(0.03 * len(ys_sorted)))
        high_slice = ys_sorted[-(n_high + 1) :]
        high_gaps = np.diff(high_slice)
        big_high = np.flatnonzero(high_gaps > gap_thresh)
        if big_high.size > 0:
            y_max = float(high_slice[int(big_high[0])])

    in_mask = (ys >= y_min - 1e-9) & (ys <= y_max + 1e-9)
    in_pts = pts[in_mask] if np.any(in_mask) else pts
    y_span = max(y_max - y_min, 0.2)
    y_mid = 0.5 * (y_min + y_max)

    cx = float(np.median(in_pts[:, 0]))
    cz = float(np.median(in_pts[:, 2]))
    radii = np.hypot(in_pts[:, 0] - cx, in_pts[:, 2] - cz)

    lower = in_pts[:, 1] < y_min + 0.35 * y_span
    upper = in_pts[:, 1] > y_max - 0.20 * y_span
    base_radius = float(np.percentile(radii[lower], 85)) if np.any(lower) else float(np.percentile(radii, 85))
    top_radius = float(np.percentile(radii[upper], 85)) if np.any(upper) else 0.25 * base_radius
    base_radius = max(base_radius, 0.15)
    top_radius = max(min(top_radius, base_radius), 0.08)

    return TreeGeometry(
        y_min=y_min,
        y_max=y_max,
        y_mid=y_mid,
        y_span=y_span,
        cx=cx,
        cz=cz,
        base_radius=base_radius,
        top_radius=top_radius,
        inlier_pts=in_pts,
    )


def kill_child_processes():
    process = psutil.Process()
    children = process.children(recursive=True)
    for child in children:
        try:
            os.kill(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(0.1)
