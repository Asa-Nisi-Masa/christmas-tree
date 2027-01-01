import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

from christmas_tree.common.scanner import (
    CameraView,
    decode_frames,
    decode_rgb_frames,
    get_pattern_mask,
    get_rgb_pattern_colors,
    get_scan_sequence,
    led_bit,
    num_code_bits,
    num_id_bits,
    reconstruct_3d,
)
from christmas_tree.common.utils import load_coordinates


# ---------------------------------------------------------------------------
# Helpers for synthetic camera projection & Procrustes comparison
# ---------------------------------------------------------------------------


def _look_at_pose(cam_pos: np.ndarray, target: np.ndarray, world_up: np.ndarray = None):
    """Build (R, t) for a camera at `cam_pos` looking at `target` (+X right, +Y down, +Z forward)."""
    if world_up is None:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_axis = target - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # points down in image
    R = np.vstack([x_axis, y_axis, z_axis])
    t = -R @ cam_pos
    return R, t


def _simulate_view(
    gt_points: Dict[int, np.ndarray],
    cam_pos: np.ndarray,
    target: np.ndarray,
    *,
    width: int = 640,
    height: int = 480,
    focal_length: float = 768.0,
    occlusion_rate: float = 0.0,
    noise_px: float = 0.0,
    outlier_rate: float = 0.0,
    world_up: np.ndarray = None,
    rng: np.random.Generator = None,
) -> CameraView:
    if rng is None:
        rng = np.random.default_rng(0)
    R, t = _look_at_pose(cam_pos, target, world_up=world_up)
    cx, cy = width * 0.5, height * 0.5

    detected: Dict[int, Tuple[float, float]] = {}
    for led_id, X in gt_points.items():
        if occlusion_rate > 0 and rng.random() < occlusion_rate:
            continue
        Xc = R @ X + t
        if Xc[2] <= 0.1:
            continue
        px = focal_length * (Xc[0] / Xc[2]) + cx
        py = focal_length * (Xc[1] / Xc[2]) + cy
        if not (5 <= px <= width - 5 and 5 <= py <= height - 5):
            continue
        if outlier_rate > 0 and rng.random() < outlier_rate:
            px = float(rng.uniform(20, width - 20))
            py = float(rng.uniform(20, height - 20))
        elif noise_px > 0:
            px += float(rng.normal(0.0, noise_px))
            py += float(rng.normal(0.0, noise_px))
        detected[led_id] = (float(px), float(py))

    return CameraView(width=width, height=height, points=detected, focal_length=focal_length)


def _procrustes_rmse(est: np.ndarray, gt: np.ndarray) -> float:
    """Compute similarity-invariant (rotation + translation + uniform scale) RMSE."""
    est_c = est - est.mean(axis=0)
    gt_c = gt - gt.mean(axis=0)
    est_norm = np.linalg.norm(est_c)
    gt_norm = np.linalg.norm(gt_c)
    est_n = est_c / est_norm
    gt_n = gt_c / gt_norm

    U, _, Vt = np.linalg.svd(est_n.T @ gt_n)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    aligned = (est_n @ R.T) * gt_norm
    return float(np.sqrt(np.mean(np.sum((aligned - gt_c) ** 2, axis=1))))


def _make_synthetic_cone_tree(n_leds: int = 500, seed: int = 123) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = {}
    for i in range(n_leds):
        y = rng.uniform(-0.85, 0.85)
        # Cone narrower at top (+y), wider at bottom (-y)
        max_r = 0.55 * (1.0 - (y + 0.85) / 1.85) + 0.05
        r = max_r * np.sqrt(rng.uniform(0.35, 1.0))
        theta = rng.uniform(0, 2 * np.pi)
        pts[i] = np.array([r * np.cos(theta), y, r * np.sin(theta)], dtype=np.float64)
    return pts


# ---------------------------------------------------------------------------
# 1. Encoding & Decoding Tests
# ---------------------------------------------------------------------------


def test_encoding_bit_counts_and_uniqueness():
    from christmas_tree.common.scanner import encode_codeword, hamming_data_columns, hamming_parity_bits

    assert num_id_bits(500) == 9
    assert hamming_parity_bits(9) == 4
    assert num_code_bits(500) == 14

    # Default sequence is zero-blue RG 2-bit (16 frames for 500 LEDs)
    seq_rg = get_scan_sequence(500)
    assert len(seq_rg) == 16
    assert seq_rg[0] == {"kind": "on"}
    assert seq_rg[1] == {"kind": "rg_bit", "group": 0, "bits": [0, 1], "value": 1}
    assert seq_rg[-1] == {"kind": "off"}

    seq_mono = get_scan_sequence(500, mode="mono")
    assert len(seq_mono) == 30
    assert seq_mono[0] == {"kind": "on"}
    assert seq_mono[-1] == {"kind": "off"}

    seq_rgb = get_scan_sequence(500, rgb=True)
    assert len(seq_rgb) == 12
    assert seq_rgb[0] == {"kind": "on"}
    assert seq_rgb[1] == {"kind": "rgb_bit", "group": 0, "bits": [0, 1, 2], "value": 1}
    assert seq_rgb[-1] == {"kind": "off"}

    id_bits = num_id_bits(500)
    n_bits = num_code_bits(500)
    cols = hamming_data_columns(id_bits)
    codes = set()
    code_ints = []
    for i in range(500):
        code = tuple(led_bit(i, b, id_bits) for b in range(n_bits))
        codes.add(code)
        c_int = encode_codeword(i, id_bits)
        code_ints.append(c_int)
        # Overall parity must be even
        assert sum(code) % 2 == 0
        # Hamming syndrome must be zero
        syn = 0
        for b, col in enumerate(cols):
            if code[b]:
                syn ^= col
        for p in range(hamming_parity_bits(id_bits)):
            if code[id_bits + p]:
                syn ^= 1 << p
        assert syn == 0
    assert len(codes) == 500

    # Bitwise complement ~code must NEVER be a valid codeword (immune to HP ringing ghosts!)
    code_int_set = set(code_ints)
    full_mask = (1 << n_bits) - 1
    for c_int in code_ints[:50]:
        assert (c_int ^ full_mask) not in code_int_set

    # Complementary masks are exact opposites and roughly balanced
    for b in range(n_bits):
        m1 = get_pattern_mask(500, b, 1)
        m0 = get_pattern_mask(500, b, 0)
        assert all(a != c for a, c in zip(m1, m0))
        assert 200 <= sum(m1) <= 300


def test_decode_frames_recovers_centroids_and_rejects_corrupted_parity():
    total_leds = 64
    H, W = 120, 160
    rng = np.random.default_rng(7)
    n_bits = num_code_bits(total_leds)
    id_bits = num_id_bits(total_leds)

    # Place 40 non-overlapping LEDs on a grid with jitter
    true_pos = {}
    for idx in range(40):
        row, col = divmod(idx, 8)
        cx = 16.0 + col * 18.0 + rng.uniform(-2.0, 2.0)
        cy = 16.0 + row * 20.0 + rng.uniform(-2.0, 2.0)
        true_pos[idx] = (cx, cy)

    yy, xx = np.mgrid[0:H, 0:W]
    # Non-zero ambient background to verify background subtraction works
    ambient = 30.0 + 10.0 * (xx / W)
    off_frame = ambient + rng.normal(0.0, 1.0, size=(H, W))

    def render_mask(lit_ids):
        img = ambient + rng.normal(0.0, 1.0, size=(H, W))
        for lid in lit_ids:
            cx, cy = true_pos[lid]
            blob = 180.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.4**2))
            img += blob
        return np.clip(img, 0, 255)

    on_frame = render_mask(true_pos.keys())
    bit_hi = []
    bit_lo = []
    for b in range(n_bits):
        hi_ids = [lid for lid in true_pos if led_bit(lid, b, id_bits) == 1]
        lo_ids = [lid for lid in true_pos if led_bit(lid, b, id_bits) == 0]
        bit_hi.append(render_mask(hi_ids))
        bit_lo.append(render_mask(lo_ids))

    # Corrupt bit 0 for LED 5 at full strength -> parity should reject it
    cx5, cy5 = true_pos[5]
    patch5 = ((xx - cx5) ** 2 + (yy - cy5) ** 2) < 25.0
    bit_hi[0][patch5], bit_lo[0][patch5] = bit_lo[0][patch5].copy(), bit_hi[0][patch5].copy()

    detected = decode_frames(off_frame, on_frame, bit_hi, bit_lo, total_leds)

    assert 5 not in detected  # parity caught single-bit corruption
    assert len(detected) == 39

    # Inject a stray 1-pixel reflection far away (150, 110) matching LED 0's exact code:
    # dominant-cluster extraction should preserve LED 0 at its real core instead of rejecting it!
    off_s = off_frame.copy()
    on_s = on_frame.copy()
    on_s[110, 150] = off_s[110, 150] + 40.0
    hi_s = [f.copy() for f in bit_hi]
    lo_s = [f.copy() for f in bit_lo]
    for b in range(n_bits):
        if led_bit(0, b, id_bits) == 1:
            hi_s[b][110, 150] = 90.0
            lo_s[b][110, 150] = 20.0
        else:
            hi_s[b][110, 150] = 20.0
            lo_s[b][110, 150] = 90.0

    detected_with_stray = decode_frames(off_s, on_s, hi_s, lo_s, total_leds)
    assert 0 in detected_with_stray
    assert abs(detected_with_stray[0][0] - true_pos[0][0]) < 0.35
    assert abs(detected_with_stray[0][1] - true_pos[0][1]) < 0.35
    for lid, (tx, ty) in true_pos.items():
        if lid == 5:
            continue
        dx, dy = detected[lid]
        assert abs(dx - tx) < 0.35
        assert abs(dy - ty) < 0.35


def test_decode_frames_handles_large_affine_drift_rotation_and_diffuse_glow():
    """Simulate 42px cumulative handheld drift + 3.5 deg wrist roll + 3% zoom + broad diffuse wash."""
    total_leds = 64
    H, W = 240, 320
    rng = np.random.default_rng(19)
    n_bits = num_code_bits(total_leds)
    id_bits = num_id_bits(total_leds)

    # Irregular non-grid constellation of 45 LEDs (including dim ones behind needles)
    true_pos = {}
    true_amp = {}
    for idx in range(45):
        row, col = divmod(idx, 9)
        cx = 55.0 + col * 26.0 + rng.uniform(-5.0, 5.0)
        cy = 50.0 + row * 32.0 + rng.uniform(-5.0, 5.0)
        true_pos[idx] = (cx, cy)
        true_amp[idx] = 35.0 if idx % 7 == 0 else 150.0  # 1/7th are dim partially-occluded LEDs

    yy, xx = np.mgrid[0:H, 0:W]
    # Ambient gradient + broad washed-out diffuse tree reflection
    ambient = 25.0 + 12.0 * (xx / W)
    diffuse_wash = 42.0 * np.exp(-((xx - 160.0) ** 2 + (yy - 120.0) ** 2) / (2.0 * 65.0**2))
    off_frame = np.clip(ambient + rng.normal(0.0, 0.8, size=(H, W)), 0, 255)

    mid_x, mid_y = W * 0.5, H * 0.5

    def render_warped(lit_ids, dx, dy, angle_deg, scale):
        rad = np.deg2rad(angle_deg)
        c, s = np.cos(rad) * scale, np.sin(rad) * scale
        img = ambient + 0.5 * diffuse_wash + rng.normal(0.0, 0.8, size=(H, W))
        for lid in lit_ids:
            x0, y0 = true_pos[lid]
            wx = c * (x0 - mid_x) - s * (y0 - mid_y) + mid_x + dx
            wy = s * (x0 - mid_x) + c * (y0 - mid_y) + mid_y + dy
            img += true_amp[lid] * np.exp(-((xx - wx) ** 2 + (yy - wy) ** 2) / (2.0 * 1.4**2))
        return np.clip(img, 0, 255)

    on_frame = np.clip(render_warped(true_pos.keys(), 0.0, 0.0, 0.0, 1.0) + 0.5 * diffuse_wash, 0, 255)

    bit_hi, bit_lo = [], []
    total_steps = 2 * n_bits
    step = 0
    for b in range(n_bits):
        hi_ids = [lid for lid in true_pos if led_bit(lid, b, id_bits) == 1]
        lo_ids = [lid for lid in true_pos if led_bit(lid, b, id_bits) == 0]

        step += 1
        t1 = step / total_steps
        bit_hi.append(render_warped(hi_ids, 42.0 * t1, -24.0 * t1, 3.5 * t1, 1.0 + 0.03 * t1))

        step += 1
        t2 = step / total_steps
        bit_lo.append(render_warped(lo_ids, 42.0 * t2, -24.0 * t2, 3.5 * t2, 1.0 + 0.03 * t2))

    detected = decode_frames(off_frame, on_frame, bit_hi, bit_lo, total_leds)
    assert len(detected) == 45
    for lid, (tx, ty) in true_pos.items():
        dx, dy = detected[lid]
        assert abs(dx - tx) < 0.6
        assert abs(dy - ty) < 0.6


def test_decode_rgb_frames_with_shake_and_channel_crosstalk():
    total_leds = 64
    H, W = 120, 160
    rng = np.random.default_rng(29)
    n_bits = num_code_bits(total_leds)
    n_groups = (n_bits + 2) // 3

    true_pos = {}
    for idx in range(36):
        row, col = divmod(idx, 6)
        true_pos[idx] = (24.0 + col * 20.0, 20.0 + row * 16.0)

    yy, xx = np.mgrid[0:H, 0:W]
    off_rgb = np.full((H, W, 3), 20.0) + rng.normal(0.0, 1.0, size=(H, W, 3))
    # Simulate 10% realistic Bayer channel crosstalk
    crosstalk = np.array([[1.0, 0.10, 0.05], [0.08, 1.0, 0.08], [0.05, 0.10, 1.0]])

    def render_rgb(colors_per_led, sx, sy):
        img = np.full((H, W, 3), 20.0) + rng.normal(0.0, 1.0, size=(H, W, 3))
        for lid, (cx, cy) in true_pos.items():
            col = crosstalk @ np.array(colors_per_led[lid], dtype=np.float64)
            if col.max() <= 0:
                continue
            blob = np.exp(-((xx - (cx + sx)) ** 2 + (yy - (cy + sy)) ** 2) / (2.0 * 1.4**2))
            img += blob[:, :, None] * col[None, None, :]
        return np.clip(img, 0, 255)

    on_rgb = render_rgb([(160, 160, 160)] * total_leds, 0.0, 0.0)
    rgb_hi, rgb_lo = [], []
    for g in range(n_groups):
        bits = list(range(g * 3, min(g * 3 + 3, n_bits)))
        hi_colors = get_rgb_pattern_colors(total_leds, bits, 1, 160)
        lo_colors = get_rgb_pattern_colors(total_leds, bits, 0, 160)
        rgb_hi.append(render_rgb(hi_colors, rng.uniform(-5, 5), rng.uniform(-5, 5)))
        rgb_lo.append(render_rgb(lo_colors, rng.uniform(-5, 5), rng.uniform(-5, 5)))

    detected = decode_rgb_frames(off_rgb, on_rgb, rgb_hi, rgb_lo, total_leds)
    assert len(detected) == 36
    for lid, (tx, ty) in true_pos.items():
        dx, dy = detected[lid]
        assert abs(dx - tx) < 0.5
        assert abs(dy - ty) < 0.5


def test_decode_rg_frames_with_large_handheld_drift_and_roll():
    from christmas_tree.common.scanner import decode_rg_frames, get_rg_pattern_colors

    total_leds = 64
    H, W = 240, 320
    rng = np.random.default_rng(43)
    n_bits = num_code_bits(total_leds)
    n_groups = (n_bits + 1) // 2

    true_pos = {}
    for idx in range(42):
        row, col = divmod(idx, 7)
        true_pos[idx] = (50.0 + col * 32.0 + rng.uniform(-4, 4), 40.0 + row * 28.0 + rng.uniform(-4, 4))

    yy, xx = np.mgrid[0:H, 0:W]
    mid_x, mid_y = W * 0.5, H * 0.5
    ambient = np.stack([30.0 + 10.0 * (xx / W), 25.0 + 8.0 * (yy / H), np.full((H, W), 15.0)], axis=-1)

    def render_rg(colors_per_led, dx, dy, angle_deg, scale):
        rad = np.deg2rad(angle_deg)
        c, s = np.cos(rad) * scale, np.sin(rad) * scale
        img = ambient + rng.normal(0.0, 0.8, size=(H, W, 3))
        for lid, (x0, y0) in true_pos.items():
            col = colors_per_led[lid]
            if col[0] == 0 and col[1] == 0:
                continue
            wx = c * (x0 - mid_x) - s * (y0 - mid_y) + mid_x + dx
            wy = s * (x0 - mid_x) + c * (y0 - mid_y) + mid_y + dy
            blob = np.exp(-((xx - wx) ** 2 + (yy - wy) ** 2) / (2.0 * 1.4**2))
            img[..., 0] += blob * col[0]
            img[..., 1] += blob * col[1]
        return np.clip(img, 0, 255)

    off_rgb = np.clip(ambient + rng.normal(0.0, 0.8, size=(H, W, 3)), 0, 255)
    on_rgb = render_rg([(180, 130, 0)] * total_leds, 0.0, 0.0, 0.0, 1.0)
    rg_hi, rg_lo = [], []
    total_steps = 2 * n_groups
    step = 0
    for g in range(n_groups):
        bits = list(range(g * 2, min(g * 2 + 2, n_bits)))
        hi_cols = get_rg_pattern_colors(total_leds, bits, 1, 180)
        lo_cols = get_rg_pattern_colors(total_leds, bits, 0, 180)
        step += 1
        t1 = step / total_steps
        rg_hi.append(render_rg(hi_cols, 38.0 * t1, -22.0 * t1, 3.5 * t1, 1.0 + 0.025 * t1))
        step += 1
        t2 = step / total_steps
        rg_lo.append(render_rg(lo_cols, 38.0 * t2, -22.0 * t2, 3.5 * t2, 1.0 + 0.025 * t2))

    detected = decode_rg_frames(off_rgb, on_rgb, rg_hi, rg_lo, total_leds)
    assert len(detected) == 42
    for lid, (tx, ty) in true_pos.items():
        dx, dy = detected[lid]
        assert abs(dx - tx) < 0.6
        assert abs(dy - ty) < 0.6


# ---------------------------------------------------------------------------
# 2. Multi-View 3D Reconstruction Tests
# ---------------------------------------------------------------------------


def test_reconstruct_3d_arbitrary_handheld_views_with_occlusion_noise_and_outliers():
    gt_points = _make_synthetic_cone_tree(n_leds=500, seed=42)
    rng = np.random.default_rng(99)

    # 4 arbitrary handheld camera positions around the tree (irregular angles, heights, distances, slight roll)
    cam_specs = [
        (0.0, 2.8, 0.05, np.array([0.02, 1.0, 0.0])),
        (78.0, 3.1, -0.10, np.array([-0.03, 1.0, 0.02])),
        (173.0, 2.6, 0.12, np.array([0.01, 1.0, -0.02])),
        (261.0, 3.0, -0.05, np.array([-0.02, 1.0, -0.01])),
    ]
    target = np.array([0.0, 0.0, 0.0])

    views = []
    for angle_deg, dist, cam_y, up_vec in cam_specs:
        rad = np.deg2rad(angle_deg)
        cam_pos = np.array([dist * np.sin(rad), cam_y, dist * np.cos(rad)], dtype=np.float64)
        views.append(
            _simulate_view(
                gt_points,
                cam_pos,
                target,
                occlusion_rate=0.35,
                noise_px=0.8,
                outlier_rate=0.02,
                world_up=up_vec,
                rng=rng,
            )
        )

    t0 = time.perf_counter()
    res = reconstruct_3d(views, reproj_threshold_px=6.0, seed=1)
    elapsed = time.perf_counter() - t0

    assert res.num_views_used == 4
    assert res.num_views_total == 4
    # With 35% occlusion across 4 views, ~88% of LEDs are visible in >= 2 views
    assert len(res.coords) >= 400
    assert res.median_reprojection_error_px < 1.5
    assert elapsed < 5.0  # fast enough even for Pi 3

    # Verify 3D accuracy against ground truth via Procrustes RMSE
    common = sorted(res.coords.keys())
    est_arr = np.array([res.coords[i] for i in common])
    gt_arr = np.array([gt_points[i] for i in common])
    rmse = _procrustes_rmse(est_arr, gt_arr)
    assert rmse < 0.03

    # Verify vertical alignment (+y is upright and scaled to ~[-1.0, 1.0])
    y_corr = float(np.corrcoef(est_arr[:, 1], gt_arr[:, 1])[0, 1])
    assert y_corr > 0.995
    assert -1.2 < est_arr[:, 1].min() < -0.85
    assert 0.85 < est_arr[:, 1].max() < 1.2


def test_reconstruct_3d_on_real_coordinates_csv():
    coords_path = Path("coordinates.csv")
    if not coords_path.exists():
        pytest.skip("coordinates.csv not present")

    raw = load_coordinates(str(coords_path))
    # Undo the legacy x*6, z*6 scaling to get realistic physical tree proportions
    gt_points = {i: np.array([x / 3.0, y, z / 3.0], dtype=np.float64) for i, (x, y, z) in raw.items()}

    rng = np.random.default_rng(7)
    angles_deg = [12.0, 88.0, 165.0, 235.0, 310.0]
    views = []
    for a in angles_deg:
        rad = np.deg2rad(a)
        cam_pos = np.array([3.2 * np.sin(rad), rng.uniform(-0.15, 0.15), 3.2 * np.cos(rad)])
        views.append(
            _simulate_view(
                gt_points,
                cam_pos,
                np.zeros(3),
                occlusion_rate=0.30,
                noise_px=0.7,
                rng=rng,
            )
        )

    res = reconstruct_3d(views)
    assert res.num_views_used == 5
    assert len(res.coords) >= int(0.85 * len(gt_points))
    assert res.median_reprojection_error_px < 1.2

    common = sorted(res.coords.keys())
    est_arr = np.array([res.coords[i] for i in common])
    gt_arr = np.array([gt_points[i] for i in common])
    assert _procrustes_rmse(est_arr, gt_arr) < 0.03
    assert float(np.corrcoef(est_arr[:, 1], gt_arr[:, 1])[0, 1]) > 0.995


def test_reconstruct_single_view_2d_fallback():
    gt_points = _make_synthetic_cone_tree(n_leds=100, seed=5)
    view = _simulate_view(gt_points, np.array([0.0, 0.0, 3.0]), np.zeros(3))
    res = reconstruct_3d([view])

    assert res.num_views_used == 1
    assert len(res.coords) == len(view.points)
    for x, y, z in res.coords.values():
        assert z == 0.0
    # Upright check: correlation between reconstructed y and ground-truth y should be positive
    common = sorted(res.coords.keys())
    est_y = np.array([res.coords[i][1] for i in common])
    gt_y = np.array([gt_points[i][1] for i in common])
    assert float(np.corrcoef(est_y, gt_y)[0, 1]) > 0.98


def test_reconstruct_skips_unusable_view_without_aborting_remaining_views():
    gt_points = _make_synthetic_cone_tree(n_leds=120, seed=31)
    rng = np.random.default_rng(12)

    views = []
    for angle_deg in (0.0, 80.0):
        rad = np.deg2rad(angle_deg)
        views.append(_simulate_view(gt_points, np.array([3.0 * np.sin(rad), 0.0, 3.0 * np.cos(rad)]), np.zeros(3), rng=rng))

    # Insert a corrupted view with scrambled 2D coordinates (high shared count, PnP fails)
    bad_pts = {lid: (float(rng.uniform(20, 620)), float(rng.uniform(20, 460))) for lid in range(90)}
    views.append(CameraView(width=640, height=480, points=bad_pts, focal_length=768.0))

    # Follow with another valid view
    rad3 = np.deg2rad(175.0)
    views.append(_simulate_view(gt_points, np.array([3.0 * np.sin(rad3), 0.0, 3.0 * np.cos(rad3)]), np.zeros(3), rng=rng))

    res = reconstruct_3d(views)
    assert res.num_views_total == 4
    assert res.num_views_used == 3
    assert len(res.coords) >= 100


def test_reconstruct_invalid_inputs():
    with pytest.raises(ValueError):
        reconstruct_3d([])

    v1 = CameraView(640, 480, {0: (100.0, 100.0), 1: (200.0, 200.0)})
    v2 = CameraView(640, 480, {0: (110.0, 100.0), 1: (210.0, 200.0)})
    with pytest.raises(ValueError):
        reconstruct_3d([v1, v2])


def test_align_and_scale_tree_filters_spatial_outliers_and_scales_exact_minmax():
    from christmas_tree.common.scanner import _align_and_scale_tree

    gt_points = _make_synthetic_cone_tree(n_leds=200, seed=5)
    # Camera +Y is down, so negate y to place cone in camera world coordinates
    pts_3d = {lid: np.array([p[0], -p[1], p[2]], dtype=np.float64) for lid, p in gt_points.items()}
    # Inject 6% depth-blowup outliers (enough to hijack p2/p98 and r_p95!)
    for k in range(12):
        pts_3d[900 + k] = np.array([2.0 + 0.5 * k, 8.0 + k, -20.0 - 2.0 * k], dtype=np.float64)

    poses = [(np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 3.0]))]
    coords_out, _ = _align_and_scale_tree(pts_3d, poses, target_half_height=1.0)

    for k in range(12):
        assert (900 + k) not in coords_out
    assert len(coords_out) == 200

    arr = np.array(list(coords_out.values()))
    assert np.isclose(arr[:, 1].min(), -1.0, atol=1e-6)
    assert np.isclose(arr[:, 1].max(), 1.0, atol=1e-6)
    # Real tree proportions preserved (not squashed into a thin vertical strip)
    assert np.percentile(np.hypot(arr[:, 0], arr[:, 2]), 75) > 0.3


def test_align_and_scale_tree_recovers_trunk_axis_on_wall_backed_partial_arc():
    """On a 200-deg wall-backed cone, trunk-axis Huber-IRLS centering avoids forward median bias."""
    from christmas_tree.common.scanner import _align_and_scale_tree

    rng = np.random.default_rng(77)
    pts_3d = {}
    # Front 200-degree arc (z > -0.17*r) around true trunk at (x=0, z=0)
    for i in range(250):
        y = rng.uniform(-0.9, 0.9)
        r = 0.55 * (1.0 - (y + 0.9) / 1.9) + 0.05
        theta = rng.uniform(-np.deg2rad(10.0), np.deg2rad(190.0))  # front semicircle + 20 deg
        # Camera +Y is down, so negate y
        pts_3d[i] = np.array([r * np.cos(theta), -y, r * np.sin(theta)], dtype=np.float64)

    # Raw median(z) is strongly biased forward (> +0.12)
    raw_z_med = float(np.median([p[2] for p in pts_3d.values()]))
    assert raw_z_med > 0.12

    poses = [(np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 3.0]))]
    coords_out, _ = _align_and_scale_tree(pts_3d, poses, target_half_height=1.0)
    # After trunk-axis alignment, points at the same height y should sit on a circle centered near (0, 0)
    # Check using the bottom half of the tree where radius is large
    bottom = np.array([p for p in coords_out.values() if p[1] < -0.2])
    # Fit exact circle to bottom points' (x, z) vs y to measure residual center offset
    # Even simpler: check the max x-extent vs z-extent: true front point has z ≈ +max_x
    r_est = np.hypot(bottom[:, 0], bottom[:, 2])
    # True radii for bottom points (y in [-1, -0.2]) are well-centered when std(r - linear(y)) is tiny
    # Compare against true trunk offset by checking where (0, 0, 0) mapped:
    # Since camera 0 was at (0, 0, -3) in world -> +z in aligned frame, check cam_pos[0] x/z offset:
    _, cam_pos = _align_and_scale_tree(pts_3d, poses, target_half_height=1.0)
    # Camera was directly on the true trunk's z-axis (x=0), so aligned cam_pos[0][0] should be ~0,
    # and the distance from (0, 0) to the true trunk (originally at 0) is |aligned_origin_z| < 0.04.
    # Verify via a reference point placed right at the trunk top (y=+0.95, x=0, z=0):
    pts_with_tip = dict(pts_3d)
    pts_with_tip[999] = np.array([0.0, -0.95, 0.0], dtype=np.float64)
    coords_tip, _ = _align_and_scale_tree(pts_with_tip, poses, target_half_height=1.0)
    tip_x, _, tip_z = coords_tip[999]
    assert abs(tip_x) < 0.04
    assert abs(tip_z) < 0.04


def test_reconstruct_3d_rejects_narrow_parallax_triangulations():
    gt_points = _make_synthetic_cone_tree(n_leds=160, seed=17)
    rng = np.random.default_rng(18)

    # Two near-identical viewpoints (0.6 deg apart) plus two wide-baseline views
    angles = [0.0, 0.6, 75.0, 165.0]
    views = []
    for a in angles:
        rad = np.deg2rad(a)
        views.append(
            _simulate_view(
                gt_points,
                np.array([3.0 * np.sin(rad), 0.0, 3.0 * np.cos(rad)]),
                np.zeros(3),
                noise_px=0.5,
                rng=rng,
            )
        )

    # Remove LED 0 from the two wide-baseline views so it is ONLY seen by the 0.6-deg pair
    views[2].points.pop(0, None)
    views[3].points.pop(0, None)

    res = reconstruct_3d(views, reproj_threshold_px=6.0, seed=2)
    assert 0 not in res.coords
    assert len(res.coords) >= 150


def test_reconstruct_3d_auto_calibrates_unknown_focal_length():
    """When focal_length=None and true phone lens is 1.04*max(W,H) (vs 0.80 default), auto-calibration recovers 3D."""
    gt_points = _make_synthetic_cone_tree(n_leds=300, seed=55)
    rng = np.random.default_rng(56)
    true_f = 1.04 * 640.0  # 28mm-eq / slightly cropped phone lens

    views = []
    for a in (0.0, 75.0, 165.0, 255.0):
        rad = np.deg2rad(a)
        v = _simulate_view(
            gt_points,
            np.array([3.2 * np.sin(rad), rng.uniform(-0.1, 0.1), 3.2 * np.cos(rad)]),
            np.zeros(3),
            focal_length=true_f,
            occlusion_rate=0.25,
            noise_px=0.5,
            rng=rng,
        )
        # Hide true focal length as happens in real phone scans
        views.append(CameraView(width=v.width, height=v.height, points=v.points, focal_length=None))

    res = reconstruct_3d(views, reproj_threshold_px=6.0, seed=3)
    assert res.num_views_used == 4
    assert len(res.coords) >= 240
    assert res.median_reprojection_error_px < 1.2

    common = sorted(res.coords.keys())
    est_arr = np.array([res.coords[i] for i in common])
    gt_arr = np.array([gt_points[i] for i in common])
    assert _procrustes_rmse(est_arr, gt_arr) < 0.03
