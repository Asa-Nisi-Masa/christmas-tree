"""Complementary binary LED encoding and pure-NumPy multi-view 3D reconstruction.

This module implements:
1. Complementary binary + parity pattern generation for fast camera scanning
   (~22 frames for 500 LEDs instead of 500 sequential frames).
2. Per-pixel binary decoding (reference implementation mirrored in the web UI).
3. Multi-view Structure-from-Motion (normalized 8-point + RANSAC Essential matrix,
   incremental DLT/LM PnP, multi-view DLT triangulation, Schur-complement
   Levenberg-Marquardt bundle adjustment with Huber weighting, and canonical
   tree alignment) using only NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Complementary Binary + Parity Encoding & Decoding
# ---------------------------------------------------------------------------


NUM_CHECK_BITS = 3


def num_id_bits(total_leds: int) -> int:
    """Number of binary bits required to uniquely represent 0..total_leds-1."""
    if total_leds <= 1:
        return 1
    return (total_leds - 1).bit_length()


def num_code_bits(total_leds: int) -> int:
    """Total code bits: ID bits + 3 parity check bits (all, even-index, odd-index).

    For 500 LEDs, 9 ID bits + 3 check bits = 12 bits, which packs cleanly into
    4 RGB frames (10 frames total including OFF/ON) with zero extra flashes.
    """
    return num_id_bits(total_leds) + NUM_CHECK_BITS


def led_bit(led_id: int, bit_index: int, id_bits: int) -> int:
    """Return bit `bit_index` (0 or 1) for `led_id`.

    - `0 .. id_bits - 1`: binary bits of `led_id`
    - `id_bits + 0`: even parity of all ID bits
    - `id_bits + 1`: even parity of even-indexed ID bits (0, 2, 4, ...)
    - `id_bits + 2`: even parity of odd-indexed ID bits (1, 3, 5, ...)
    """
    if bit_index < id_bits:
        return (led_id >> bit_index) & 1
    if bit_index == id_bits:
        return led_id.bit_count() & 1
    if bit_index == id_bits + 1:
        return (led_id & 0x55555555).bit_count() & 1
    if bit_index == id_bits + 2:
        return (led_id & 0xAAAAAAAA).bit_count() & 1
    raise ValueError(f"bit_index {bit_index} out of range for id_bits={id_bits}")


def get_pattern_mask(total_leds: int, bit_index: int, value: int) -> List[bool]:
    """Return a boolean mask of length `total_leds` for a complementary bit frame."""
    if value not in (0, 1):
        raise ValueError(f"value must be 0 or 1, got {value}")
    id_bits = num_id_bits(total_leds)
    return [led_bit(i, bit_index, id_bits) == value for i in range(total_leds)]


def get_scan_sequence(total_leds: int, *, rgb: bool = True) -> List[Dict]:
    """Return the ordered list of flash patterns for a single camera view.

    When `rgb=True` (default), packs 3 bits per frame into the R, G, B channels
    (10 frames total for 500 LEDs instead of 22, ~2.2x faster for handheld scans).
    """
    n_bits = num_code_bits(total_leds)
    seq: List[Dict] = [
        {"kind": "off"},
        {"kind": "on"},
    ]
    if rgb:
        for group_idx, start in enumerate(range(0, n_bits, 3)):
            bits = list(range(start, min(start + 3, n_bits)))
            seq.append({"kind": "rgb_bit", "group": group_idx, "bits": bits, "value": 1})
            seq.append({"kind": "rgb_bit", "group": group_idx, "bits": bits, "value": 0})
    else:
        for bit in range(n_bits):
            seq.append({"kind": "bit", "bit": bit, "value": 1})
            seq.append({"kind": "bit", "bit": bit, "value": 0})
    return seq


def get_rgb_pattern_colors(
    total_leds: int,
    bits: Sequence[int],
    value: int,
    brightness: int,
) -> List[Tuple[int, int, int]]:
    """Return per-LED (r, g, b) tuples for an RGB multi-bit complementary frame."""
    if value not in (0, 1):
        raise ValueError(f"value must be 0 or 1, got {value}")
    if not (1 <= len(bits) <= 3):
        raise ValueError(f"bits must have 1..3 entries, got {len(bits)}")
    id_bits = num_id_bits(total_leds)
    b0 = bits[0]
    b1 = bits[1] if len(bits) > 1 else None
    b2 = bits[2] if len(bits) > 2 else None
    return [
        (
            brightness if led_bit(i, b0, id_bits) == value else 0,
            brightness if (b1 is not None and led_bit(i, b1, id_bits) == value) else 0,
            brightness if (b2 is not None and led_bit(i, b2, id_bits) == value) else 0,
        )
        for i in range(total_leds)
    ]


def _estimate_frame_shift(
    frame: np.ndarray,
    ref_xs: np.ndarray,
    ref_ys: np.ndarray,
    ref_weights: np.ndarray,
    max_shift: int = 10,
) -> Tuple[int, int]:
    """Estimate integer (dx, dy) translation of `frame` relative to reference LED pixels.

    Uses a fast coarse-to-fine search maximizing weighted intensity at shifted
    reference coordinates, compensating for handheld camera drift during a scan.
    """
    if ref_xs.size == 0 or max_shift <= 0:
        return (0, 0)

    H, W = frame.shape
    best_dx, best_dy = 0, 0
    best_score = -1.0

    def _eval_shift(dx: int, dy: int) -> float:
        sx = ref_xs + dx
        sy = ref_ys + dy
        valid = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        if not np.any(valid):
            return -1.0
        return float(np.dot(frame[sy[valid], sx[valid]], ref_weights[valid]))

    # Coarse search (step 2)
    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            score = _eval_shift(dx, dy)
            if score > best_score:
                best_score = score
                best_dx, best_dy = dx, dy

    # Fine search around best coarse shift
    cx, cy = best_dx, best_dy
    for dy in range(max(-max_shift, cy - 2), min(max_shift, cy + 2) + 1):
        for dx in range(max(-max_shift, cx - 2), min(max_shift, cx + 2) + 1):
            score = _eval_shift(dx, dy)
            if score > best_score:
                best_score = score
                best_dx, best_dy = dx, dy

    return (best_dx, best_dy)


def _sample_shifted_smooth(frame: np.ndarray, ys: np.ndarray, xs: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Sample `frame` at (ys + dy, xs + dx) with a mild 5-point cross smoothing kernel."""
    H, W = frame.shape
    sy = np.clip(ys + dy, 0, H - 1)
    sx = np.clip(xs + dx, 0, W - 1)
    sy_m = np.clip(sy - 1, 0, H - 1)
    sy_p = np.clip(sy + 1, 0, H - 1)
    sx_m = np.clip(sx - 1, 0, W - 1)
    sx_p = np.clip(sx + 1, 0, W - 1)
    return (
        4.0 * frame[sy, sx] + frame[sy_m, sx] + frame[sy_p, sx] + frame[sy, sx_m] + frame[sy, sx_p]
    ) * 0.125


def _select_peak_anchors(
    diff: np.ndarray,
    min_on_diff: float,
    max_anchors: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select local-maximum bright pixels spread across the frame for shake alignment."""
    H, W = diff.shape
    if H < 3 or W < 3:
        ys, xs = np.nonzero(diff >= min_on_diff)
        return xs, ys, diff[ys, xs]

    center = diff[1:-1, 1:-1]
    is_peak = (
        (center >= min_on_diff)
        & (center >= diff[:-2, :-2])
        & (center >= diff[:-2, 1:-1])
        & (center >= diff[:-2, 2:])
        & (center >= diff[1:-1, :-2])
        & (center >= diff[1:-1, 2:])
        & (center >= diff[2:, :-2])
        & (center >= diff[2:, 1:-1])
        & (center >= diff[2:, 2:])
    )
    py, px = np.nonzero(is_peak)
    if py.size == 0:
        ys, xs = np.nonzero(diff >= min_on_diff)
        return xs[:max_anchors], ys[:max_anchors], diff[ys[:max_anchors], xs[:max_anchors]]

    py = py + 1
    px = px + 1
    pw = diff[py, px]
    if pw.size > max_anchors:
        top = np.argpartition(pw, -max_anchors)[-max_anchors:]
        px, py, pw = px[top], py[top], pw[top]
    return px, py, pw


def _check_code_valid(bits: np.ndarray, id_bits: int, total_leds: int) -> Optional[int]:
    """Return `led_id` if all 3 check bits match and `led_id < total_leds`, else None."""
    led_id = 0
    for b in range(id_bits):
        if bits[b]:
            led_id |= 1 << b
    if led_id >= total_leds:
        return None
    if (led_id.bit_count() & 1) != int(bits[id_bits]):
        return None
    if ((led_id & 0x55555555).bit_count() & 1) != int(bits[id_bits + 1]):
        return None
    if ((led_id & 0xAAAAAAAA).bit_count() & 1) != int(bits[id_bits + 2]):
        return None
    return led_id


def _soft_decode_pixels(
    deltas: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    weights: np.ndarray,
    id_bits: int,
    total_leds: int,
    *,
    min_bit_diff: float,
    min_pixels: int,
    max_cluster_std: float,
) -> Dict[int, Tuple[float, float]]:
    """Decode per-pixel `(n_bits, N)` signed deltas with 1-bit soft-decision correction."""
    n_bits, n_px = deltas.shape
    abs_d = np.abs(deltas)
    # Require at least (n_bits - 1) bits to exceed min_bit_diff
    weak_counts = np.sum(abs_d < min_bit_diff, axis=0)
    keep = weak_counts <= 1
    if not np.any(keep):
        return {}

    deltas = deltas[:, keep]
    abs_d = abs_d[:, keep]
    ys = ys[keep]
    xs = xs[keep]
    weights = weights[keep]

    hard_bits = (deltas > 0).astype(np.uint8)
    weak_idx = np.argmin(abs_d, axis=0)
    # Compute second-smallest confidence per pixel
    sorted_conf = np.partition(abs_d, 1, axis=0)
    min_conf = sorted_conf[0]
    second_conf = sorted_conf[1]

    decoded_ids = np.full(ys.size, -1, dtype=np.int32)
    for k in range(ys.size):
        b_arr = hard_bits[:, k]
        w_i = int(weak_idx[k])
        lid = _check_code_valid(b_arr, id_bits, total_leds)
        if lid is not None:
            decoded_ids[k] = lid
            continue
        # Try flipping the single weakest bit if it is genuinely low-confidence
        if min_conf[k] < min_bit_diff or min_conf[k] < 0.6 * second_conf[k]:
            b_try = b_arr.copy()
            b_try[w_i] ^= 1
            lid = _check_code_valid(b_try, id_bits, total_leds)
            if lid is not None:
                decoded_ids[k] = lid

    ok = decoded_ids >= 0
    ys = ys[ok]
    xs = xs[ok]
    weights = weights[ok]
    led_ids = decoded_ids[ok]

    detected: Dict[int, Tuple[float, float]] = {}
    for led_id in np.unique(led_ids):
        mask = led_ids == led_id
        if int(np.sum(mask)) < min_pixels:
            continue
        lx = xs[mask].astype(np.float64)
        ly = ys[mask].astype(np.float64)
        lw = weights[mask].astype(np.float64)
        w_sum = lw.sum()
        cx = float(np.dot(lx, lw) / w_sum)
        cy = float(np.dot(ly, lw) / w_sum)

        if lx.size > 1:
            std = float(np.sqrt(np.mean((lx - cx) ** 2 + (ly - cy) ** 2)))
            if std > max_cluster_std:
                continue

        detected[int(led_id)] = (cx, cy)

    return detected


def decode_frames(
    off_frame: np.ndarray,
    on_frame: np.ndarray,
    bit_hi_frames: Sequence[np.ndarray],
    bit_lo_frames: Sequence[np.ndarray],
    total_leds: int,
    *,
    min_on_diff: float = 18.0,
    min_bit_diff: float = 6.0,
    min_pixels: int = 1,
    max_cluster_std: float = 20.0,
    max_shift: int = 10,
) -> Dict[int, Tuple[float, float]]:
    """Decode per-LED 2D pixel centroids from complementary binary grayscale frames.

    Automatically compensates for small handheld camera drift (`max_shift` px)
    across frames by aligning each bit frame to the `on - off` LED constellation
    and uses 3-check-bit soft-decision decoding to recover single weak bits.
    """
    id_bits = num_id_bits(total_leds)
    n_bits = num_code_bits(total_leds)
    if len(bit_hi_frames) != n_bits or len(bit_lo_frames) != n_bits:
        raise ValueError(f"Expected {n_bits} bit frame pairs, got {len(bit_hi_frames)} and {len(bit_lo_frames)}")

    on_f = np.asarray(on_frame, dtype=np.float32)
    off_f = np.asarray(off_frame, dtype=np.float32)
    diff = on_f - off_f

    ys, xs = np.nonzero(diff >= min_on_diff)
    if ys.size == 0:
        return {}

    weights = diff[ys, xs]
    ref_xs, ref_ys, ref_w = _select_peak_anchors(diff, min_on_diff)

    deltas = np.empty((n_bits, ys.size), dtype=np.float32)
    for b in range(n_bits):
        hi_f = np.asarray(bit_hi_frames[b], dtype=np.float32)
        lo_f = np.asarray(bit_lo_frames[b], dtype=np.float32)

        dx_hi, dy_hi = _estimate_frame_shift(hi_f - off_f, ref_xs, ref_ys, ref_w, max_shift=max_shift)
        dx_lo, dy_lo = _estimate_frame_shift(lo_f - off_f, ref_xs, ref_ys, ref_w, max_shift=max_shift)

        hi_v = _sample_shifted_smooth(hi_f, ys, xs, dx_hi, dy_hi)
        lo_v = _sample_shifted_smooth(lo_f, ys, xs, dx_lo, dy_lo)
        deltas[b] = hi_v - lo_v

    return _soft_decode_pixels(
        deltas,
        ys,
        xs,
        weights,
        id_bits,
        total_leds,
        min_bit_diff=min_bit_diff,
        min_pixels=min_pixels,
        max_cluster_std=max_cluster_std,
    )


def decode_rgb_frames(
    off_frame: np.ndarray,
    on_frame: np.ndarray,
    rgb_hi_frames: Sequence[np.ndarray],
    rgb_lo_frames: Sequence[np.ndarray],
    total_leds: int,
    *,
    min_on_diff: float = 18.0,
    min_bit_diff: float = 6.0,
    min_pixels: int = 1,
    max_cluster_std: float = 20.0,
    max_shift: int = 10,
) -> Dict[int, Tuple[float, float]]:
    """Decode per-LED 2D centroids from RGB 3-bit-per-frame complementary images.

    Each input frame has shape `(H, W, 3)` in RGB order.
    """
    id_bits = num_id_bits(total_leds)
    n_bits = num_code_bits(total_leds)
    n_groups = (n_bits + 2) // 3
    if len(rgb_hi_frames) != n_groups or len(rgb_lo_frames) != n_groups:
        raise ValueError(f"Expected {n_groups} RGB frame pairs, got {len(rgb_hi_frames)} and {len(rgb_lo_frames)}")

    def _to_luma(rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb, dtype=np.float32)
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    off_luma = _to_luma(off_frame)
    on_luma = _to_luma(on_frame)
    diff = on_luma - off_luma

    ys, xs = np.nonzero(diff >= min_on_diff)
    if ys.size == 0:
        return {}

    weights = diff[ys, xs]
    ref_xs, ref_ys, ref_w = _select_peak_anchors(diff, min_on_diff)

    deltas = np.empty((n_bits, ys.size), dtype=np.float32)
    for g in range(n_groups):
        hi_rgb = np.asarray(rgb_hi_frames[g], dtype=np.float32)
        lo_rgb = np.asarray(rgb_lo_frames[g], dtype=np.float32)
        dx_hi, dy_hi = _estimate_frame_shift(_to_luma(hi_rgb) - off_luma, ref_xs, ref_ys, ref_w, max_shift=max_shift)
        dx_lo, dy_lo = _estimate_frame_shift(_to_luma(lo_rgb) - off_luma, ref_xs, ref_ys, ref_w, max_shift=max_shift)

        for ch in range(3):
            bit_idx = g * 3 + ch
            if bit_idx >= n_bits:
                break
            hi_v = _sample_shifted_smooth(hi_rgb[..., ch], ys, xs, dx_hi, dy_hi)
            lo_v = _sample_shifted_smooth(lo_rgb[..., ch], ys, xs, dx_lo, dy_lo)
            deltas[bit_idx] = hi_v - lo_v

    return _soft_decode_pixels(
        deltas,
        ys,
        xs,
        weights,
        id_bits,
        total_leds,
        min_bit_diff=min_bit_diff,
        min_pixels=min_pixels,
        max_cluster_std=max_cluster_std,
    )


# ---------------------------------------------------------------------------
# 2. Geometry Primitives (Rodrigues, Projection, Triangulation, Essential, PnP)
# ---------------------------------------------------------------------------


@dataclass
class CameraView:
    """2D LED detections from a single handheld camera viewpoint."""

    width: int
    height: int
    points: Dict[int, Tuple[float, float]]
    focal_length: Optional[float] = None

    def effective_focal_length(self) -> float:
        if self.focal_length is not None and self.focal_length > 0:
            return float(self.focal_length)
        # Modern phone rear cameras are ~24-28mm eq (~0.75-0.85 * max(W, H))
        return 0.8 * float(max(self.width, self.height))

    def normalize(self, px: float, py: float) -> Tuple[float, float]:
        f = self.effective_focal_length()
        return ((px - self.width * 0.5) / f, (py - self.height * 0.5) / f)


@dataclass
class ReconstructionResult:
    """Output of multi-view 3D reconstruction."""

    coords: Dict[int, Tuple[float, float, float]]
    num_views_used: int
    num_views_total: int
    mean_reprojection_error_px: float
    median_reprojection_error_px: float
    per_led_view_count: Dict[int, int]
    camera_positions: List[Tuple[float, float, float]]


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _rodrigues_to_matrix(rvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64) + _skew(rvec)
    k = rvec / theta
    K = _skew(k)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    cos_theta = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if np.pi - theta < 1e-5:
        # Near 180 degrees: extract axis from diagonal of (R + I) / 2
        B = 0.5 * (R + np.eye(3))
        idx = int(np.argmax(np.diag(B)))
        axis = np.sqrt(np.maximum(np.diag(B), 0.0))
        for j in range(3):
            if j != idx and B[idx, j] < 0:
                axis[j] = -axis[j]
        norm = np.linalg.norm(axis)
        if norm > 1e-12:
            axis /= norm
        return axis * theta
    denom = 2.0 * np.sin(theta)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / denom
    return axis * theta


def _normalize_2d_points(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization of (N, 2) points."""
    mean = pts.mean(axis=0)
    shifted = pts - mean
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-8)
    T = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    norm_pts = shifted * scale
    return norm_pts, T


def _eight_point_essential(pts1: np.ndarray, pts2: np.ndarray) -> Optional[np.ndarray]:
    """Estimate Essential matrix E satisfying x2^T E x1 = 0 via normalized 8-point."""
    if len(pts1) < 8:
        return None
    n1, T1 = _normalize_2d_points(pts1)
    n2, T2 = _normalize_2d_points(pts2)

    x1, y1 = n1[:, 0], n1[:, 1]
    x2, y2 = n2[:, 0], n2[:, 1]
    A = np.column_stack([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, np.ones_like(x1)])

    _, _, Vt = np.linalg.svd(A)
    F_norm = Vt[-1].reshape(3, 3)
    E_raw = T2.T @ F_norm @ T1

    # Enforce Essential matrix singular value constraint (s, s, 0)
    U, S, Vt_e = np.linalg.svd(E_raw)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt_e) < 0:
        Vt_e[-1, :] *= -1
    s = 0.5 * (S[0] + S[1])
    if s < 1e-12:
        return None
    return U @ np.diag([s, s, 0.0]) @ Vt_e


def _sampson_errors(E: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Squared Sampson epipolar distance in normalized image units."""
    x1 = np.column_stack([pts1, np.ones(len(pts1))])
    x2 = np.column_stack([pts2, np.ones(len(pts2))])
    Ex1 = (E @ x1.T).T
    Etx2 = (E.T @ x2.T).T
    num = np.sum(x2 * Ex1, axis=1) ** 2
    denom = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.maximum(denom, 1e-15)


def _estimate_essential_ransac(
    pts1: np.ndarray,
    pts2: np.ndarray,
    threshold_norm: float,
    rng: np.random.Generator,
    max_iters: int = 300,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """RANSAC Essential matrix estimation with inlier refit."""
    n = len(pts1)
    if n < 8:
        return None, np.zeros(n, dtype=bool)

    thresh_sq = threshold_norm**2
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_E: Optional[np.ndarray] = None

    iters = 1 if n == 8 else max_iters
    for _ in range(iters):
        idx = rng.choice(n, size=8, replace=False)
        E = _eight_point_essential(pts1[idx], pts2[idx])
        if E is None:
            continue
        errs = _sampson_errors(E, pts1, pts2)
        inliers = errs < thresh_sq
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_E = E
            # Early exit if nearly all points are inliers
            if count >= max(8, int(0.95 * n)) and _ > 30:
                break

    if best_E is None or best_count < 8:
        return None, np.zeros(n, dtype=bool)

    # Refit on all inliers
    E_refit = _eight_point_essential(pts1[best_inliers], pts2[best_inliers])
    if E_refit is not None:
        errs = _sampson_errors(E_refit, pts1, pts2)
        inliers = errs < thresh_sq
        if int(np.sum(inliers)) >= best_count:
            best_E = E_refit
            best_inliers = inliers

    return best_E, best_inliers


def _triangulate_point_dlt(
    observations: Sequence[Tuple[np.ndarray, np.ndarray, Tuple[float, float]]],
) -> Optional[np.ndarray]:
    """Linear DLT triangulation of a single 3D point from >= 2 normalized views."""
    if len(observations) < 2:
        return None
    rows = []
    for R, t, (xn, yn) in observations:
        P = np.hstack([R, t.reshape(3, 1)])
        rows.append(xn * P[2] - P[0])
        rows.append(yn * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-12:
        return None
    return Xh[:3] / Xh[3]


def _decompose_essential_and_choose_pose(
    E: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Decompose E into (R, t) with cheirality check; also return median parallax angle (rad)."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1

    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2
    t = U[:, 2]
    t = t / max(float(np.linalg.norm(t)), 1e-12)

    I3 = np.eye(3, dtype=np.float64)
    z3 = np.zeros(3, dtype=np.float64)

    best_score = -1
    best_pose: Optional[Tuple[np.ndarray, np.ndarray, float]] = None

    # Sample up to 60 inliers for fast cheirality testing
    step = max(1, len(pts1) // 60)
    sample_idx = range(0, len(pts1), step)

    for R_cand in (R1, R2):
        for t_cand in (t, -t):
            c2 = -R_cand.T @ t_cand
            good = 0
            angles = []
            for k in sample_idx:
                X = _triangulate_point_dlt([(I3, z3, (pts1[k, 0], pts1[k, 1])), (R_cand, t_cand, (pts2[k, 0], pts2[k, 1]))])
                if X is None:
                    continue
                z1 = X[2]
                z2 = (R_cand @ X + t_cand)[2]
                if z1 > 0.0 and z2 > 0.0:
                    good += 1
                    r1 = X / max(float(np.linalg.norm(X)), 1e-12)
                    r2 = (X - c2) / max(float(np.linalg.norm(X - c2)), 1e-12)
                    cos_a = np.clip(float(np.dot(r1, r2)), -1.0, 1.0)
                    angles.append(float(np.arccos(cos_a)))
            if good > best_score and angles:
                best_score = good
                best_pose = (R_cand, t_cand, float(np.median(angles)))

    return best_pose


def _pnp_dlt(pts3d: np.ndarray, pts2d: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Direct Linear Transform PnP for >= 6 3D-2D correspondences (normalized coords)."""
    n = len(pts3d)
    if n < 6:
        return None

    # Normalize 3D points for numerical conditioning
    mean3 = pts3d.mean(axis=0)
    shifted3 = pts3d - mean3
    scale3 = float(np.mean(np.linalg.norm(shifted3, axis=1)))
    if scale3 < 1e-8:
        return None
    X = shifted3 / scale3

    A = np.zeros((2 * n, 12), dtype=np.float64)
    for i in range(n):
        Xi, Yi, Zi = X[i]
        u, v = pts2d[i]
        A[2 * i] = [Xi, Yi, Zi, 1.0, 0.0, 0.0, 0.0, 0.0, -u * Xi, -u * Yi, -u * Zi, -u]
        A[2 * i + 1] = [0.0, 0.0, 0.0, 0.0, Xi, Yi, Zi, 1.0, -v * Xi, -v * Yi, -v * Zi, -v]

    _, _, Vt = np.linalg.svd(A)
    P_norm = Vt[-1].reshape(3, 4)

    # Undo 3D normalization: P = P_norm @ [[I/s, -mean/s], [0, 1]]
    M = P_norm[:, :3] / scale3
    p4 = P_norm[:, 3] - M @ mean3

    # Ensure median depth is positive
    depths = (M[2] @ pts3d.T) + p4[2]
    if np.median(depths) < 0:
        M = -M
        p4 = -p4

    # Project M onto SO(3) * scale
    U, S, Vt_m = np.linalg.svd(M)
    R = U @ Vt_m
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt_m
    scale = float(np.mean(S))
    if scale < 1e-12:
        return None
    t = p4 / scale
    return R, t


def _refine_pnp_lm(
    R_init: np.ndarray,
    t_init: np.ndarray,
    pts3d: np.ndarray,
    pts2d: np.ndarray,
    huber_delta: float = 0.015,
    max_iters: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Refine camera pose (R, t) via Levenberg-Marquardt with Huber weighting."""
    R = R_init.copy()
    t = t_init.copy()
    lam = 1e-3

    for _ in range(max_iters):
        Xc = (R @ pts3d.T).T + t  # (N, 3)
        z = Xc[:, 2]
        valid = z > 1e-4
        if int(np.sum(valid)) < 4:
            break

        Xv = Xc[valid]
        uv = pts2d[valid]
        inv_z = 1.0 / Xv[:, 2]
        u_pred = Xv[:, 0] * inv_z
        v_pred = Xv[:, 1] * inv_z
        ru = u_pred - uv[:, 0]
        rv = v_pred - uv[:, 1]
        err = np.hypot(ru, rv)

        # Huber weights
        w = np.where(err <= huber_delta, 1.0, huber_delta / np.maximum(err, 1e-12))
        cost = float(np.sum(w * (ru**2 + rv**2)))

        # Analytical Jacobian wrt left-perturbation [dw (3), dt (3)] in camera frame:
        # dXc = -skew(Xc) @ dw + dt
        x, y, inv_z2 = Xv[:, 0], Xv[:, 1], inv_z**2
        m = len(Xv)
        J = np.empty((2 * m, 6), dtype=np.float64)
        # du/d[wx, wy, wz, tx, ty, tz]
        J[0::2, 0] = -x * y * inv_z2
        J[0::2, 1] = 1.0 + (x * x) * inv_z2
        J[0::2, 2] = -y * inv_z
        J[0::2, 3] = inv_z
        J[0::2, 4] = 0.0
        J[0::2, 5] = -x * inv_z2
        # dv/d[wx, wy, wz, tx, ty, tz]
        J[1::2, 0] = -(1.0 + (y * y) * inv_z2)
        J[1::2, 1] = x * y * inv_z2
        J[1::2, 2] = x * inv_z
        J[1::2, 3] = 0.0
        J[1::2, 4] = inv_z
        J[1::2, 5] = -y * inv_z2

        r = np.empty(2 * m, dtype=np.float64)
        r[0::2] = ru
        r[1::2] = rv
        w2 = np.repeat(w, 2)

        Jw = J * w2[:, None]
        H = Jw.T @ J
        g = Jw.T @ r

        diag = np.maximum(np.diag(H), 1e-6)
        try:
            step = -np.linalg.solve(H + lam * np.diag(diag), g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        dR = _rodrigues_to_matrix(step[:3])
        R_new = dR @ R
        t_new = dR @ t + step[3:]

        Xc_new = (R_new @ pts3d[valid].T).T + t_new
        if np.any(Xc_new[:, 2] <= 1e-4):
            lam *= 10.0
            continue
        ru_new = Xc_new[:, 0] / Xc_new[:, 2] - uv[:, 0]
        rv_new = Xc_new[:, 1] / Xc_new[:, 2] - uv[:, 1]
        cost_new = float(np.sum(w * (ru_new**2 + rv_new**2)))

        if cost_new < cost:
            R, t = R_new, t_new
            lam = max(lam * 0.3, 1e-7)
            if float(np.linalg.norm(step)) < 1e-8:
                break
        else:
            lam = min(lam * 5.0, 1e7)

    return R, t


def _estimate_pnp_ransac(
    pts3d: np.ndarray,
    pts2d: np.ndarray,
    threshold_norm: float,
    rng: np.random.Generator,
    max_iters: int = 150,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """RANSAC DLT PnP followed by LM refinement on inliers."""
    n = len(pts3d)
    if n < 6:
        return None

    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # Always try all points first (fast path when observations are clean)
    candidates = [np.arange(n)]
    if n > 6:
        for _ in range(max_iters):
            candidates.append(rng.choice(n, size=6, replace=False))

    for idx in candidates:
        pose = _pnp_dlt(pts3d[idx], pts2d[idx])
        if pose is None:
            continue
        R, t = pose
        Xc = (R @ pts3d.T).T + t
        valid = Xc[:, 2] > 1e-4
        errs = np.full(n, np.inf)
        errs[valid] = np.hypot(Xc[valid, 0] / Xc[valid, 2] - pts2d[valid, 0], Xc[valid, 1] / Xc[valid, 2] - pts2d[valid, 1])
        inliers = errs < threshold_norm
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_pose = (R, t)
            if count >= max(6, int(0.9 * n)):
                break

    if best_pose is None or best_count < 6:
        return None

    R_ref, t_ref = _refine_pnp_lm(best_pose[0], best_pose[1], pts3d[best_inliers], pts2d[best_inliers])
    Xc = (R_ref @ pts3d.T).T + t_ref
    valid = Xc[:, 2] > 1e-4
    errs = np.full(n, np.inf)
    errs[valid] = np.hypot(Xc[valid, 0] / Xc[valid, 2] - pts2d[valid, 0], Xc[valid, 1] / Xc[valid, 2] - pts2d[valid, 1])
    inliers = errs < threshold_norm
    if int(np.sum(inliers)) >= 6:
        R_ref, t_ref = _refine_pnp_lm(R_ref, t_ref, pts3d[inliers], pts2d[inliers])
        best_inliers = inliers

    return R_ref, t_ref, best_inliers


# ---------------------------------------------------------------------------
# 3. Schur-Complement Bundle Adjustment (Pure NumPy)
# ---------------------------------------------------------------------------


def _bundle_adjustment(
    poses: List[Tuple[np.ndarray, np.ndarray]],
    points_3d: np.ndarray,
    cam_indices: np.ndarray,
    pt_indices: np.ndarray,
    obs_2d: np.ndarray,
    *,
    huber_delta: float = 0.012,
    max_iters: int = 25,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Jointly refine all camera poses (fixing cam 0) and 3D points via Schur-complement LM."""
    num_cams = len(poses)
    num_pts = len(points_3d)
    if num_cams < 2 or num_pts == 0:
        return poses, points_3d

    Rs = [R.copy() for R, _ in poses]
    ts = [t.copy() for _, t in poses]
    X = points_3d.copy()
    lam = 1e-3

    # Camera 0 is gauge-fixed; optimize cameras 1..num_cams-1
    free_cams = num_cams - 1
    cam_dof = 6 * free_cams

    for _ in range(max_iters):
        # Compute residuals and Huber weights for all observations
        R_arr = np.array(Rs)
        t_arr = np.array(ts)

        # Xc[k] = R[cam_k] @ X[pt_k] + t[cam_k]
        Xk = X[pt_indices]  # (K, 3)
        Rk = R_arr[cam_indices]  # (K, 3, 3)
        tk = t_arr[cam_indices]  # (K, 3)
        Xc = np.einsum("kij,kj->ki", Rk, Xk) + tk

        z = Xc[:, 2]
        if np.any(z <= 1e-5):
            break

        inv_z = 1.0 / z
        inv_z2 = inv_z * inv_z
        x, y = Xc[:, 0], Xc[:, 1]
        ru = x * inv_z - obs_2d[:, 0]
        rv = y * inv_z - obs_2d[:, 1]
        err = np.hypot(ru, rv)
        w = np.where(err <= huber_delta, 1.0, huber_delta / np.maximum(err, 1e-12))
        cost = float(np.sum(w * (ru**2 + rv**2)))

        # Build normal equations:
        # U (6*free_cams, 6*free_cams), V (num_pts, 3, 3), W (num_pts, 6*free_cams, 3)
        U_mat = np.zeros((cam_dof, cam_dof), dtype=np.float64)
        V_mat = np.zeros((num_pts, 3, 3), dtype=np.float64)
        W_mat = np.zeros((num_pts, cam_dof, 3), dtype=np.float64)
        g_cam = np.zeros(cam_dof, dtype=np.float64)
        g_pt = np.zeros((num_pts, 3), dtype=np.float64)

        # Projection Jacobian wrt Xc: (K, 2, 3)
        J_proj = np.zeros((len(obs_2d), 2, 3), dtype=np.float64)
        J_proj[:, 0, 0] = inv_z
        J_proj[:, 0, 2] = -x * inv_z2
        J_proj[:, 1, 1] = inv_z
        J_proj[:, 1, 2] = -y * inv_z2

        # Point Jacobian: J_p = J_proj @ Rk -> (K, 2, 3)
        J_p = np.einsum("kij,kjl->kil", J_proj, Rk)

        # Camera Jacobian (left perturbation in camera frame): (K, 2, 6)
        J_c = np.zeros((len(obs_2d), 2, 6), dtype=np.float64)
        J_c[:, 0, 0] = -x * y * inv_z2
        J_c[:, 0, 1] = 1.0 + (x * x) * inv_z2
        J_c[:, 0, 2] = -y * inv_z
        J_c[:, 0, 3] = inv_z
        J_c[:, 0, 5] = -x * inv_z2
        J_c[:, 1, 0] = -(1.0 + (y * y) * inv_z2)
        J_c[:, 1, 1] = x * y * inv_z2
        J_c[:, 1, 2] = x * inv_z
        J_c[:, 1, 4] = inv_z
        J_c[:, 1, 5] = -y * inv_z2

        res = np.column_stack([ru, rv])  # (K, 2)

        # Accumulate point Hessians V_j and gradients g_pt_j (vectorized via np.add.at)
        wJ_p = J_p * w[:, None, None]
        Vp_k = np.einsum("kji,kjl->kil", wJ_p, J_p)  # (K, 3, 3)
        gp_k = np.einsum("kji,kj->ki", wJ_p, res)  # (K, 3)
        np.add.at(V_mat, pt_indices, Vp_k)
        np.add.at(g_pt, pt_indices, gp_k)

        # Accumulate camera Hessians U, cross terms W, and g_cam for free cameras (cam_idx >= 1)
        for c in range(1, num_cams):
            mask = cam_indices == c
            if not np.any(mask):
                continue
            s = 6 * (c - 1)
            Jc_m = J_c[mask]
            Jp_m = J_p[mask]
            w_m = w[mask]
            res_m = res[mask]
            pts_m = pt_indices[mask]

            wJc = Jc_m * w_m[:, None, None]
            U_mat[s : s + 6, s : s + 6] += np.einsum("kji,kjl->il", wJc, Jc_m)
            g_cam[s : s + 6] += np.einsum("kji,kj->i", wJc, res_m)
            W_blocks = np.einsum("kji,kjl->kil", wJc, Jp_m)  # (Kc, 6, 3)
            np.add.at(W_mat, (pts_m, slice(s, s + 6)), W_blocks)

        # Damping (Levenberg-Marquardt)
        U_damp = U_mat + lam * np.diag(np.maximum(np.diag(U_mat), 1e-6))
        V_diag = np.maximum(np.diagonal(V_mat, axis1=1, axis2=2), 1e-6)
        V_damp = V_mat.copy()
        idx3 = np.arange(3)
        V_damp[:, idx3, idx3] += lam * V_diag

        try:
            V_inv = np.linalg.inv(V_damp)  # (num_pts, 3, 3)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        # Schur complement: S = U_damp - sum_j W_j V_j^{-1} W_j^T
        WV_inv = np.einsum("ncj,njk->nck", W_mat, V_inv)  # (num_pts, cam_dof, 3)
        S_mat = U_damp - np.einsum("nck,ndk->cd", WV_inv, W_mat)
        rhs_cam = -g_cam + np.einsum("nck,nk->c", WV_inv, g_pt)

        try:
            d_cam = np.linalg.solve(S_mat, rhs_cam)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        # Back-substitute point updates
        d_pt = np.einsum("nij,nj->ni", V_inv, -g_pt - np.einsum("ncj,c->nj", W_mat, d_cam))

        # Apply tentative step
        Rs_new = [Rs[0].copy()]
        ts_new = [ts[0].copy()]
        for c in range(1, num_cams):
            s = 6 * (c - 1)
            step_c = d_cam[s : s + 6]
            dR = _rodrigues_to_matrix(step_c[:3])
            Rs_new.append(dR @ Rs[c])
            ts_new.append(dR @ ts[c] + step_c[3:])
        X_new = X + d_pt

        # Evaluate new cost
        R_new_arr = np.array(Rs_new)
        t_new_arr = np.array(ts_new)
        Xc_new = np.einsum("kij,kj->ki", R_new_arr[cam_indices], X_new[pt_indices]) + t_new_arr[cam_indices]
        if np.any(Xc_new[:, 2] <= 1e-5):
            lam *= 10.0
            continue

        ru_new = Xc_new[:, 0] / Xc_new[:, 2] - obs_2d[:, 0]
        rv_new = Xc_new[:, 1] / Xc_new[:, 2] - obs_2d[:, 1]
        cost_new = float(np.sum(w * (ru_new**2 + rv_new**2)))

        if cost_new < cost:
            Rs, ts, X = Rs_new, ts_new, X_new
            lam = max(lam * 0.3, 1e-7)
            step_norm = float(np.linalg.norm(d_cam) + np.linalg.norm(d_pt) / max(np.sqrt(num_pts), 1.0))
            if step_norm < 1e-7:
                break
        else:
            lam = min(lam * 5.0, 1e7)

    return list(zip(Rs, ts)), X


# ---------------------------------------------------------------------------
# 4. Canonical Tree Alignment & Full Multi-View Reconstruction Entry Point
# ---------------------------------------------------------------------------


def _align_and_scale_tree(
    points_3d: Dict[int, np.ndarray],
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    target_half_height: float = 1.0,
) -> Tuple[Dict[int, Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Align reconstructed tree so +y is up, centered at origin, scaled to target_half_height."""
    if not points_3d:
        return {}, []

    # Average camera world-up vectors: camera +Y is down, so world up is -R[1, :]
    up_vecs = np.array([-R[1, :] for R, _ in poses], dtype=np.float64)
    y_axis = up_vecs.mean(axis=0)
    y_norm = float(np.linalg.norm(y_axis))
    y_axis = y_axis / y_norm if y_norm > 1e-8 else np.array([0.0, 1.0, 0.0])

    # Use view 0's right axis projected orthogonal to y_axis as +x
    x_raw = poses[0][0][0, :]
    x_axis = x_raw - float(np.dot(x_raw, y_axis)) * y_axis
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(y_axis[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        x_axis = fallback - float(np.dot(fallback, y_axis)) * y_axis
        x_axis /= float(np.linalg.norm(x_axis))
    else:
        x_axis /= x_norm

    # Right-handed frame: +z points toward camera 0 (front in draw.js)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= float(np.linalg.norm(z_axis))

    R_align = np.vstack([x_axis, y_axis, z_axis])  # rows are new basis vectors

    ids = list(points_3d.keys())
    pts = np.array([points_3d[i] for i in ids], dtype=np.float64)
    aligned = (R_align @ pts.T).T

    # Robust centering: median horizontally, percentile midpoint vertically
    cx = float(np.median(aligned[:, 0]))
    cz = float(np.median(aligned[:, 2]))
    y_lo, y_hi = np.percentile(aligned[:, 1], [2, 98])
    cy = 0.5 * float(y_lo + y_hi)
    center = np.array([cx, cy, cz], dtype=np.float64)
    aligned -= center

    half_h = 0.5 * float(y_hi - y_lo)
    scale = (target_half_height / half_h) if half_h > 1e-6 else 1.0
    aligned *= scale

    coords_out = {led_id: (float(p[0]), float(p[1]), float(p[2])) for led_id, p in zip(ids, aligned)}

    cam_positions = []
    for R, t in poses:
        cam_world = -R.T @ t
        cam_aligned = (R_align @ cam_world - center) * scale
        cam_positions.append((float(cam_aligned[0]), float(cam_aligned[1]), float(cam_aligned[2])))

    return coords_out, cam_positions


def reconstruct_3d(
    views: Sequence[CameraView],
    *,
    reproj_threshold_px: float = 12.0,
    target_half_height: float = 1.0,
    seed: int = 42,
) -> ReconstructionResult:
    """Reconstruct 3D LED coordinates from 1 or more handheld camera views.

    - With 1 view, produces a centered 2D map on the z=0 plane.
    - With >= 2 views, estimates relative camera poses automatically from shared
      LED correspondences, triangulates all LEDs seen in >= 2 views, refines
      everything with Schur-complement bundle adjustment, and aligns +y up.
    """
    num_views_total = len(views)
    if num_views_total == 0:
        raise ValueError("At least one camera view is required")

    # Single-view 2D fallback
    if num_views_total == 1:
        view = views[0]
        if not view.points:
            return ReconstructionResult({}, 1, 1, 0.0, 0.0, {}, [(0.0, 0.0, 3.0)])
        ids = list(view.points.keys())
        pts_norm = np.array([view.normalize(px, py) for px, py in (view.points[i] for i in ids)], dtype=np.float64)
        # Keep in camera coords (+y down); _align_and_scale_tree flips via -R[1, :] to +y up
        pts_3d = {led_id: np.array([p[0], p[1], 0.0]) for led_id, p in zip(ids, pts_norm)}
        dummy_pose = [(np.eye(3, dtype=np.float64), np.array([0.0, 0.0, 3.0]))]
        coords_out, cam_pos = _align_and_scale_tree(pts_3d, dummy_pose, target_half_height=target_half_height)
        return ReconstructionResult(
            coords=coords_out,
            num_views_used=1,
            num_views_total=1,
            mean_reprojection_error_px=0.0,
            median_reprojection_error_px=0.0,
            per_led_view_count={i: 1 for i in coords_out},
            camera_positions=cam_pos,
        )

    rng = np.random.default_rng(seed)

    # Pre-normalize all 2D observations per view
    norm_views: List[Dict[int, Tuple[float, float]]] = [
        {led_id: v.normalize(px, py) for led_id, (px, py) in v.points.items()} for v in views
    ]
    focals = [v.effective_focal_length() for v in views]

    # Step 1: Choose best initial pair (most inliers * good parallax)
    best_pair = None
    best_pair_score = -1.0
    best_pair_pose = None

    for i in range(num_views_total):
        for j in range(i + 1, num_views_total):
            shared = sorted(set(norm_views[i].keys()) & set(norm_views[j].keys()))
            if len(shared) < 8:
                continue
            pts1 = np.array([norm_views[i][k] for k in shared], dtype=np.float64)
            pts2 = np.array([norm_views[j][k] for k in shared], dtype=np.float64)
            thresh_norm = reproj_threshold_px / min(focals[i], focals[j])
            E, inliers = _estimate_essential_ransac(pts1, pts2, thresh_norm, rng)
            if E is None or int(np.sum(inliers)) < 8:
                continue
            pose_info = _decompose_essential_and_choose_pose(E, pts1[inliers], pts2[inliers])
            if pose_info is None:
                continue
            R_ij, t_ij, med_angle = pose_info
            # Prefer pairs with strong parallax (cap bonus at 45 deg so 90 deg doesn't penalize overlap)
            angle_weight = min(med_angle, np.deg2rad(45.0))
            score = float(np.sum(inliers)) * angle_weight
            if score > best_pair_score:
                best_pair_score = score
                best_pair = (i, j)
                best_pair_pose = (R_ij, t_ij)

    if best_pair is None or best_pair_pose is None:
        raise ValueError("Could not initialize 3D pose: views do not share enough consistent LED detections")

    v0, v1 = best_pair
    registered_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        v0: (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
        v1: best_pair_pose,
    }
    points_3d: Dict[int, np.ndarray] = {}

    def _triangulate_robust(obs_list):
        """Triangulate from obs_list = [(R, t, (xn, yn), f), ...], rejecting outlier views."""
        max_err = reproj_threshold_px * 2.0

        def _score_point(X_cand):
            inlier_obs = []
            err_sum = 0.0
            for item in obs_list:
                R, t, (xn, yn), f = item
                Xc = R @ X_cand + t
                if Xc[2] <= 1e-4:
                    continue
                err_px = float(np.hypot(Xc[0] / Xc[2] - xn, Xc[1] / Xc[2] - yn)) * f
                if err_px <= max_err:
                    inlier_obs.append(item)
                    err_sum += err_px
            return inlier_obs, err_sum

        X_all = _triangulate_point_dlt([(R, t, uv) for R, t, uv, _ in obs_list])
        if X_all is not None:
            inliers, _ = _score_point(X_all)
            if len(inliers) == len(obs_list):
                return X_all

        if len(obs_list) == 2:
            if X_all is None:
                return None
            inliers, _ = _score_point(X_all)
            return X_all if len(inliers) == 2 else None

        # With >= 3 views, find best pairwise hypothesis and re-triangulate on all its inliers
        best_inliers = []
        best_err = float("inf")
        n_obs = len(obs_list)
        for a in range(n_obs):
            for b in range(a + 1, n_obs):
                X_pair = _triangulate_point_dlt([(obs_list[a][0], obs_list[a][1], obs_list[a][2]), (obs_list[b][0], obs_list[b][1], obs_list[b][2])])
                if X_pair is None:
                    continue
                inliers, err_sum = _score_point(X_pair)
                if len(inliers) > len(best_inliers) or (len(inliers) == len(best_inliers) and err_sum < best_err):
                    best_inliers = inliers
                    best_err = err_sum

        if len(best_inliers) < 2:
            return None
        return _triangulate_point_dlt([(R, t, uv) for R, t, uv, _ in best_inliers])

    def _triangulate_all_visible() -> None:
        all_leds = set()
        for v_idx in registered_poses:
            all_leds.update(norm_views[v_idx].keys())

        for led_id in all_leds:
            obs = [
                (registered_poses[v_idx][0], registered_poses[v_idx][1], norm_views[v_idx][led_id], focals[v_idx])
                for v_idx in registered_poses
                if led_id in norm_views[v_idx]
            ]
            if len(obs) < 2:
                continue
            X = _triangulate_robust(obs)
            if X is not None:
                points_3d[led_id] = X

    _triangulate_all_visible()

    # Step 2: Incrementally register remaining views via PnP
    while len(registered_poses) < num_views_total:
        best_next = None
        best_shared_count = 0
        for v_idx in range(num_views_total):
            if v_idx in registered_poses:
                continue
            shared_count = sum(1 for k in norm_views[v_idx] if k in points_3d)
            if shared_count > best_shared_count:
                best_shared_count = shared_count
                best_next = v_idx

        if best_next is None or best_shared_count < 6:
            break

        shared_ids = [k for k in norm_views[best_next] if k in points_3d]
        pts3d_arr = np.array([points_3d[k] for k in shared_ids], dtype=np.float64)
        pts2d_arr = np.array([norm_views[best_next][k] for k in shared_ids], dtype=np.float64)
        thresh_norm = (reproj_threshold_px * 1.5) / focals[best_next]

        pnp_res = _estimate_pnp_ransac(pts3d_arr, pts2d_arr, thresh_norm, rng)
        if pnp_res is None:
            break

        R_next, t_next, _ = pnp_res
        registered_poses[best_next] = (R_next, t_next)
        _triangulate_all_visible()

    # Step 3: Global Schur-complement Bundle Adjustment
    reg_view_order = sorted(registered_poses.keys())
    view_to_slot = {v_idx: slot for slot, v_idx in enumerate(reg_view_order)}
    poses_list = [registered_poses[v_idx] for v_idx in reg_view_order]

    led_order = sorted(points_3d.keys())
    led_to_slot = {led_id: slot for slot, led_id in enumerate(led_order)}
    X_arr = np.array([points_3d[led_id] for led_id in led_order], dtype=np.float64)

    cam_idx_list = []
    pt_idx_list = []
    obs_2d_list = []
    for v_idx in reg_view_order:
        R, t = registered_poses[v_idx]
        f = focals[v_idx]
        slot_c = view_to_slot[v_idx]
        for led_id, (xn, yn) in norm_views[v_idx].items():
            if led_id not in led_to_slot:
                continue
            Xc = R @ points_3d[led_id] + t
            if Xc[2] <= 1e-4:
                continue
            err_px = float(np.hypot(Xc[0] / Xc[2] - xn, Xc[1] / Xc[2] - yn)) * f
            if err_px <= reproj_threshold_px * 3.0:
                cam_idx_list.append(slot_c)
                pt_idx_list.append(led_to_slot[led_id])
                obs_2d_list.append((xn, yn))

    if obs_2d_list:
        huber_norm = (reproj_threshold_px * 0.5) / float(np.mean([focals[v] for v in reg_view_order]))
        poses_list, X_arr = _bundle_adjustment(
            poses_list,
            X_arr,
            np.array(cam_idx_list, dtype=np.int32),
            np.array(pt_idx_list, dtype=np.int32),
            np.array(obs_2d_list, dtype=np.float64),
            huber_delta=huber_norm,
        )

    # Step 4: Final outlier filtering & reprojection error metrics
    final_points: Dict[int, np.ndarray] = {}
    per_led_views: Dict[int, int] = {}
    all_errors_px: List[float] = []

    for slot_p, led_id in enumerate(led_order):
        X_pt = X_arr[slot_p]
        led_errs = []
        for slot_c, v_idx in enumerate(reg_view_order):
            if led_id not in norm_views[v_idx]:
                continue
            R, t = poses_list[slot_c]
            Xc = R @ X_pt + t
            if Xc[2] <= 1e-4:
                continue
            xn, yn = norm_views[v_idx][led_id]
            err_px = float(np.hypot(Xc[0] / Xc[2] - xn, Xc[1] / Xc[2] - yn)) * focals[v_idx]
            if err_px <= reproj_threshold_px:
                led_errs.append(err_px)
        if len(led_errs) >= 2:
            final_points[led_id] = X_pt
            per_led_views[led_id] = len(led_errs)
            all_errors_px.extend(led_errs)

    coords_out, cam_positions = _align_and_scale_tree(
        final_points, poses_list, target_half_height=target_half_height
    )
    mean_err = float(np.mean(all_errors_px)) if all_errors_px else 0.0
    median_err = float(np.median(all_errors_px)) if all_errors_px else 0.0

    return ReconstructionResult(
        coords=coords_out,
        num_views_used=len(reg_view_order),
        num_views_total=num_views_total,
        mean_reprojection_error_px=mean_err,
        median_reprojection_error_px=median_err,
        per_led_view_count=per_led_views,
        camera_positions=cam_positions,
    )
