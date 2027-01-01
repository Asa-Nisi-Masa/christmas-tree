import time

import numpy as np
import pytest

from christmas_tree.common import effect_registry


class _StopEffect(Exception):
    pass


class _StrictPixels:
    """Mock NeoPixel strip that enforces the exact 3-tuple Python int (0..255) contract."""

    def __init__(self, n: int, stop_after_shows: int = 4):
        self._buf = [(0, 0, 0)] * n
        self.shows = 0
        self._stop_after = stop_after_shows

    def _validate(self, val):
        assert isinstance(val, tuple), f"Expected tuple, got {type(val).__name__}: {val!r}"
        assert len(val) == 3, f"Expected 3-tuple, got length {len(val)}"
        for c in val:
            assert isinstance(c, int) and not isinstance(c, bool), f"Expected Python int, got {type(c).__name__}"
            assert 0 <= c <= 255, f"Channel out of range: {c}"

    def __getitem__(self, idx):
        return self._buf[idx]

    def __setitem__(self, idx, val):
        self._validate(val)
        self._buf[idx] = val

    def fill(self, val):
        self._validate(val)
        self._buf = [val] * len(self._buf)

    def show(self):
        self.shows += 1
        if self.shows >= self._stop_after:
            raise _StopEffect()


def _make_sparse_proportional_cone():
    """Sparse LED indices (non-contiguous!) on a realistic y in [-1, 1] slim cone."""
    rng = np.random.default_rng(123)
    coords = {}
    for led_id in range(0, 500, 3):  # sparse indices: 0, 3, 6, ..., 498
        y = float(rng.uniform(-1.0, 1.0))
        r = (0.45 * (1.0 - (y + 1.0) / 2.0) + 0.04) * float(np.sqrt(rng.uniform(0.3, 1.0)))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        coords[led_id] = (r * float(np.cos(theta)), y, r * float(np.sin(theta)))
    # Guarantee exact [-1, 1] vertical bounds
    coords[0] = (0.45, -1.0, 0.0)
    coords[3] = (0.0, 1.0, 0.0)
    return coords


@pytest.mark.parametrize("effect_name", sorted(effect_registry.get_display_names()))
def test_effect_contract_and_smoke(effect_name, monkeypatch):
    fn = effect_registry.get_effect(effect_name)
    coords = _make_sparse_proportional_cone()
    pixels = _StrictPixels(500, stop_after_shows=25)

    # Advance a synthetic monotonic clock so dt/t-based effects progress cleanly without sleeping
    clock = [1000.0]

    def _fake_time():
        clock[0] += 0.05
        return clock[0]

    def _fake_sleep(dt):
        if dt >= 100:
            raise _StopEffect()
        clock[0] += 0.05

    monkeypatch.setattr(time, "time", _fake_time)
    monkeypatch.setattr(time, "sleep", _fake_sleep)

    with pytest.raises(_StopEffect):
        fn(pixels, coords)

    assert pixels.shows >= 1
    # At least one LED must have been lit non-black
    assert any(c != (0, 0, 0) for c in pixels._buf)


def test_analyze_tree_geometry_preserves_clean_bounds_and_skips_floor_loop():
    from christmas_tree.common.utils import analyze_tree_geometry

    # 1. Clean cone [-1, 1] -> exact bounds preserved
    clean = _make_sparse_proportional_cone()
    g_clean = analyze_tree_geometry(clean)
    assert np.isclose(g_clean.y_min, -1.0, atol=1e-6)
    assert np.isclose(g_clean.y_max, 1.0, atol=1e-6)
    assert g_clean.base_radius > g_clean.top_radius

    # 2. Tree spanning [-0.51, 1.0] with 3 dangling floor-wire LEDs at [-1.0, -0.96]
    rng = np.random.default_rng(9)
    with_loop = {}
    for i in range(200):
        y = float(rng.uniform(-0.51, 1.0))
        r = 0.42 * (1.0 - (y + 0.51) / 1.51) + 0.05
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        with_loop[i] = (r * float(np.cos(theta)), y, r * float(np.sin(theta)))
    with_loop[0] = (0.4, -0.51, 0.0)
    with_loop[1] = (0.0, 1.0, 0.0)
    with_loop[900] = (0.2, -1.0, -0.3)
    with_loop[901] = (0.25, -0.98, -0.32)
    with_loop[902] = (0.22, -0.96, -0.31)

    g_loop = analyze_tree_geometry(with_loop)
    assert np.isclose(g_loop.y_min, -0.51, atol=1e-6)
    assert np.isclose(g_loop.y_max, 1.0, atol=1e-6)
    assert np.isclose(g_loop.y_mid, 0.245, atol=1e-3)
