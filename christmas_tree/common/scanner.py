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
# 1. Extended Hamming Complementary Binary Encoding & Decoding
# ---------------------------------------------------------------------------


def num_id_bits(total_leds: int) -> int:
    """Number of binary bits required to uniquely represent 0..total_leds-1."""
    if total_leds <= 1:
        return 1
    return (total_leds - 1).bit_length()


def hamming_parity_bits(id_bits: int) -> int:
    """Smallest r such that a shortened Hamming code can protect `id_bits` data bits."""
    r = 2
    while (1 << r) - r - 1 < id_bits:
        r += 1
    return r


def hamming_data_columns(id_bits: int) -> List[int]:
    """Return the `id_bits` non-power-of-two syndrome columns (>= 3) for Extended Hamming."""
    cols: List[int] = []
    c = 3
    while len(cols) < id_bits:
        if c & (c - 1):  # skip powers of 2 (reserved for parity bits)
            cols.append(c)
        c += 1
    return cols


def num_code_bits(total_leds: int) -> int:
    """Total code bits: ID bits + Hamming parity bits + 1 overall parity bit (d_min = 4).

    For 500 LEDs (`id_bits=9`), this is a (14, 9) Extended Hamming code (14 bits),
    providing 16x lower false-positive rate than 1-bit parity and rejecting
    bitwise-complement ringing ghosts.
    """
    id_bits = num_id_bits(total_leds)
    return id_bits + hamming_parity_bits(id_bits) + 1


def encode_codeword(led_id: int, id_bits: int) -> int:
    """Return the full Extended Hamming codeword integer for `led_id`."""
    r = hamming_parity_bits(id_bits)
    cols = hamming_data_columns(id_bits)
    code = led_id & ((1 << id_bits) - 1)
    syn = 0
    for b in range(id_bits):
        if (code >> b) & 1:
            syn ^= cols[b]
    code |= (syn & ((1 << r) - 1)) << id_bits
    p_all = code.bit_count() & 1
    code |= p_all << (id_bits + r)
    return code


def led_bit(led_id: int, bit_index: int, id_bits: int) -> int:
    """Return bit `bit_index` (0 or 1) of the Extended Hamming codeword for `led_id`."""
    total_bits = id_bits + hamming_parity_bits(id_bits) + 1
    if not (0 <= bit_index < total_bits):
        raise ValueError(f"bit_index {bit_index} out of range for id_bits={id_bits}")
    return (encode_codeword(led_id, id_bits) >> bit_index) & 1


def get_pattern_mask(total_leds: int, bit_index: int, value: int) -> List[bool]:
    """Return a boolean mask of length `total_leds` for a complementary bit frame."""
    if value not in (0, 1):
        raise ValueError(f"value must be 0 or 1, got {value}")
    id_bits = num_id_bits(total_leds)
    return [led_bit(i, bit_index, id_bits) == value for i in range(total_leds)]


def get_scan_sequence(total_leds: int, *, mode: str = "rg", rgb: Optional[bool] = None) -> List[Dict]:
    """Return the ordered list of flash patterns for a single camera view.

    Modes:
    - `"rg"` (default): packs 2 bits per frame into Red + Green with Blue=0
      (16 frames for 500 LEDs). Eliminates blue diffuse fog, Green->Blue Bayer
      crosstalk, and 5V strip voltage drop while staying fast for handheld use.
    - `"mono"`: Warm Red-Green monochrome flashes (30 frames for 500 LEDs) for
      maximum per-bit SNR on static/stand scans.
    - `"rgb"`: legacy 3-bit-per-frame R, G, B packing.
    """
    if rgb is not None:
        mode = "rgb" if rgb else "mono"
    n_bits = num_code_bits(total_leds)
    seq: List[Dict] = [{"kind": "on"}]
    if mode == "rg":
        for group_idx, start in enumerate(range(0, n_bits, 2)):
            bits = list(range(start, min(start + 2, n_bits)))
            seq.append({"kind": "rg_bit", "group": group_idx, "bits": bits, "value": 1})
            seq.append({"kind": "rg_bit", "group": group_idx, "bits": bits, "value": 0})
    elif mode == "rgb":
        for group_idx, start in enumerate(range(0, n_bits, 3)):
            bits = list(range(start, min(start + 3, n_bits)))
            seq.append({"kind": "rgb_bit", "group": group_idx, "bits": bits, "value": 1})
            seq.append({"kind": "rgb_bit", "group": group_idx, "bits": bits, "value": 0})
    else:
        for bit in range(n_bits):
            seq.append({"kind": "bit", "bit": bit, "value": 1})
            seq.append({"kind": "bit", "bit": bit, "value": 0})
    seq.append({"kind": "off"})
    return seq


def get_rg_pattern_colors(
    total_leds: int,
    bits: Sequence[int],
    value: int,
    brightness: int,
) -> List[Tuple[int, int, int]]:
    """Return per-LED (r, g, 0) tuples for a zero-blue RG 2-bit complementary frame."""
    if value not in (0, 1):
        raise ValueError(f"value must be 0 or 1, got {value}")
    if not (1 <= len(bits) <= 2):
        raise ValueError(f"bits must have 1..2 entries, got {len(bits)}")
    id_bits = num_id_bits(total_leds)
    r_lvl = max(10, min(255, int(brightness)))
    g_lvl = max(10, min(255, int(round(r_lvl * 0.72))))
    b0 = bits[0]
    b1 = bits[1] if len(bits) > 1 else None
    return [
        (
            r_lvl if led_bit(i, b0, id_bits) == value else 0,
            g_lvl if (b1 is not None and led_bit(i, b1, id_bits) == value) else 0,
            0,
        )
        for i in range(total_leds)
    ]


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


def _box_blur_2d(img: np.ndarray, radius: int = 10) -> np.ndarray:
    """Fast 2D box blur via summed-area table (integral image) in pure NumPy."""
    H, W = img.shape
    r = max(1, int(radius))
    pad = np.pad(img.astype(np.float64), ((1, 0), (1, 0)), mode="constant")
    sat = np.cumsum(np.cumsum(pad, axis=0), axis=1)

    y0 = np.maximum(0, np.arange(H) - r)[:, None]
    y1 = np.minimum(H, np.arange(H) + r + 1)[:, None]
    x0 = np.maximum(0, np.arange(W) - r)[None, :]
    x1 = np.minimum(W, np.arange(W) + r + 1)[None, :]

    sums = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
    counts = (y1 - y0) * (x1 - x0)
    return (sums / counts).astype(np.float32)


def _highpass_frame(img: np.ndarray, radius: int = 10, bg_weight: float = 1.0) -> np.ndarray:
    """Suppress broad diffuse glow / ambient lighting while preserving sharp LED cores."""
    f = np.asarray(img, dtype=np.float32)
    return np.maximum(0.0, f - bg_weight * _box_blur_2d(f, radius=radius))


def _select_peak_anchors(
    hp_diff: np.ndarray,
    min_prominence: float,
    max_anchors: int = 280,
    nms_radius: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select well-separated local-maximum LED peaks across the frame via NMS."""
    H, W = hp_diff.shape
    if H < 3 or W < 3:
        ys, xs = np.nonzero(hp_diff >= min_prominence)
        return xs, ys, hp_diff[ys, xs]

    center = hp_diff[1:-1, 1:-1]
    is_peak = (
        (center >= min_prominence)
        & (center >= hp_diff[:-2, :-2])
        & (center >= hp_diff[:-2, 1:-1])
        & (center >= hp_diff[:-2, 2:])
        & (center >= hp_diff[1:-1, :-2])
        & (center >= hp_diff[1:-1, 2:])
        & (center >= hp_diff[2:, :-2])
        & (center >= hp_diff[2:, 1:-1])
        & (center >= hp_diff[2:, 2:])
    )
    py, px = np.nonzero(is_peak)
    if py.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    py = py + 1
    px = px + 1
    pw = hp_diff[py, px]
    order = np.argsort(-pw)

    rad_sq = nms_radius * nms_radius
    kept_x: List[int] = []
    kept_y: List[int] = []
    kept_w: List[float] = []
    for idx in order:
        x_c = int(px[idx])
        y_c = int(py[idx])
        if any((x_c - kx) ** 2 + (y_c - ky) ** 2 < rad_sq for kx, ky in zip(kept_x, kept_y)):
            continue
        kept_x.append(x_c)
        kept_y.append(y_c)
        kept_w.append(float(pw[idx]))
        if len(kept_x) >= max_anchors:
            break

    return (
        np.array(kept_x, dtype=np.int32),
        np.array(kept_y, dtype=np.int32),
        np.array(kept_w, dtype=np.float32),
    )


def _estimate_affine_transform(
    hp_frame: np.ndarray,
    ref_xs: np.ndarray,
    ref_ys: np.ndarray,
    ref_weights: np.ndarray,
    *,
    prev_affine: Optional[np.ndarray] = None,
    seed_dx: float = 0.0,
    seed_dy: float = 0.0,
    search_radius: int = 24,
    max_shift: int = 100,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Estimate a 2x3 affine transform mapping reference `(x, y)` into `hp_frame`.

    Chains the full 2x3 `prev_affine` (preserving accumulated wrist roll and zoom!)
    before running coarse-to-fine translation search and Huber-weighted IRLS 2D
    affine least-squares refinement.
    """
    H, W = hp_frame.shape
    if ref_xs.size == 0 or max_shift <= 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), (0.0, 0.0)

    if prev_affine is not None:
        base = np.asarray(prev_affine, dtype=np.float64).copy()
    else:
        base = np.array(
            [
                [1.0, 0.0, float(np.clip(seed_dx, -max_shift, max_shift))],
                [0.0, 1.0, float(np.clip(seed_dy, -max_shift, max_shift))],
            ],
            dtype=np.float64,
        )

    sqrt_w = np.sqrt(np.maximum(ref_weights, 1.0))
    px0 = base[0, 0] * ref_xs + base[0, 1] * ref_ys + base[0, 2]
    py0 = base[1, 0] * ref_xs + base[1, 1] * ref_ys + base[1, 2]

    # Lightly smooth (3x3) for coarse integer shift search so step-2 sampling never misses sharp sub-pixel peaks
    hp_coarse = _box_blur_2d(hp_frame, radius=1)
    best_ddx, best_ddy = 0, 0
    best_score = -1.0

    def _eval_delta(ddx: int, ddy: int) -> float:
        sx = np.rint(px0 + ddx).astype(np.int32)
        sy = np.rint(py0 + ddy).astype(np.int32)
        valid = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
        if not np.any(valid):
            return -1.0
        raw_score = float(np.dot(hp_coarse[sy[valid], sx[valid]], sqrt_w[valid]))
        dist_sq = float(ddx * ddx + ddy * ddy)
        return raw_score / (1.0 + 0.0003 * dist_sq)

    for ddy in range(-search_radius, search_radius + 1, 2):
        for ddx in range(-search_radius, search_radius + 1, 2):
            score = _eval_delta(ddx, ddy)
            if score > best_score:
                best_score = score
                best_ddx, best_ddy = ddx, ddy

    cx, cy = best_ddx, best_ddy
    for ddy in range(cy - 2, cy + 3):
        for ddx in range(cx - 2, cx + 3):
            score = _eval_delta(ddx, ddy)
            if score > best_score:
                best_score = score
                best_ddx, best_ddy = ddx, ddy

    affine = base.copy()
    affine[0, 2] += float(best_ddx)
    affine[1, 2] += float(best_ddy)

    # Sub-pixel IRLS affine refinement against lit anchor peaks
    for local_r in (7, 3):
        src_pts = []
        dst_pts = []
        for rx, ry, rw in zip(ref_xs, ref_ys, ref_weights):
            px = int(round(affine[0, 0] * rx + affine[0, 1] * ry + affine[0, 2]))
            py = int(round(affine[1, 0] * rx + affine[1, 1] * ry + affine[1, 2]))
            x0, x1 = max(1, px - local_r), min(W - 2, px + local_r)
            y0, y1 = max(1, py - local_r), min(H - 2, py + local_r)
            if x0 > x1 or y0 > y1:
                continue
            patch = hp_frame[y0 : y1 + 1, x0 : x1 + 1]
            rel_idx = int(np.argmax(patch))
            ry_p, rx_p = divmod(rel_idx, patch.shape[1])
            peak_val = float(patch[ry_p, rx_p])
            if peak_val < max(5.0, 0.25 * float(rw)):
                continue
            mx, my = x0 + rx_p, y0 + ry_p
            sub = hp_frame[my - 1 : my + 2, mx - 1 : mx + 2]
            w_sum = float(sub.sum())
            if w_sum <= 1e-6:
                continue
            yy_s, xx_s = np.mgrid[my - 1 : my + 2, mx - 1 : mx + 2]
            sx_sub = float((xx_s * sub).sum() / w_sum)
            sy_sub = float((yy_s * sub).sum() / w_sum)
            src_pts.append((float(rx), float(ry), 1.0))
            dst_pts.append((sx_sub, sy_sub))

        if len(src_pts) < 12:
            break

        A_src = np.asarray(src_pts, dtype=np.float64)
        B_dst = np.asarray(dst_pts, dtype=np.float64)
        w_irls = np.ones(len(A_src), dtype=np.float64)
        cand = affine.copy()
        valid_fit = True
        for _ in range(3):
            Aw = A_src * w_irls[:, None]
            ATA = Aw.T @ A_src
            if abs(float(np.linalg.det(ATA))) < 1e-6:
                valid_fit = False
                break
            sol = np.linalg.solve(ATA, Aw.T @ B_dst)
            cand = sol.T
            pred = A_src @ sol
            errs = np.hypot(pred[:, 0] - B_dst[:, 0], pred[:, 1] - B_dst[:, 1])
            w_irls = np.where(errs <= 1.5, 1.0, 1.5 / np.maximum(errs, 1e-9))

        if valid_fit:
            det = cand[0, 0] * cand[1, 1] - cand[0, 1] * cand[1, 0]
            if 0.85 <= det <= 1.18 and abs(cand[0, 1]) <= 0.28 and abs(cand[1, 0]) <= 0.28:
                affine = cand

    mid_x, mid_y = W * 0.5, H * 0.5
    center_dx = float(affine[0, 0] * mid_x + affine[0, 1] * mid_y + affine[0, 2] - mid_x)
    center_dy = float(affine[1, 0] * mid_x + affine[1, 1] * mid_y + affine[1, 2] - mid_y)
    return affine, (center_dx, center_dy)


def _sample_affine_smooth(frame: np.ndarray, ys: np.ndarray, xs: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Bilinearly sample `frame` at `affine @ [xs, ys, 1]` with mild sub-pixel smoothing."""
    H, W = frame.shape
    fx = affine[0, 0] * xs + affine[0, 1] * ys + affine[0, 2]
    fy = affine[1, 0] * xs + affine[1, 1] * ys + affine[1, 2]

    def _bilinear(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        cx = np.clip(px, 0.0, W - 1.001)
        cy = np.clip(py, 0.0, H - 1.001)
        x0 = np.floor(cx).astype(np.int32)
        y0 = np.floor(cy).astype(np.int32)
        tx = cx - x0
        ty = cy - y0
        v00 = frame[y0, x0]
        v10 = frame[y0, x0 + 1]
        v01 = frame[y0 + 1, x0]
        v11 = frame[y0 + 1, x0 + 1]
        return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)

    s = 0.8
    return (
        4.0 * _bilinear(fx, fy)
        + _bilinear(fx - s, fy)
        + _bilinear(fx + s, fy)
        + _bilinear(fx, fy - s)
        + _bilinear(fx, fy + s)
    ) * 0.125


def _aggregate_dominant_clusters(
    hi_vals: np.ndarray,
    lo_vals: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    id_bits: int,
    total_leds: int,
    *,
    min_bit_diff: float = 2.0,
    min_avg_diff: float = 3.0,
    min_pos_peak: float = 2.0,
    min_pixels: int = 1,
    cluster_radius: float = 12.0,
    min_cluster_ratio: float = 0.45,
) -> Dict[int, Tuple[float, float]]:
    """Decode Extended-Hamming-verified pixels with anti-ringing check and dominant cluster extraction."""
    deltas = hi_vals - lo_vals
    abs_d = np.abs(deltas)
    min_d = abs_d.min(axis=0)
    avg_d = abs_d.mean(axis=0)
    min_lit = np.maximum(hi_vals, lo_vals).min(axis=0)

    strong = (min_d >= min_bit_diff) & (avg_d >= min_avg_diff) & (min_lit >= min_pos_peak)
    if not np.any(strong):
        return {}

    code_bits = (deltas[:, strong] > 0).astype(np.int32)
    ys = ys[strong]
    xs = xs[strong]
    weights = avg_d[strong] * min_d[strong]

    r = hamming_parity_bits(id_bits)
    cols = hamming_data_columns(id_bits)
    n_bits = id_bits + r + 1

    # Verify Extended Hamming syndrome == 0 and overall parity == 0
    syn = np.zeros(code_bits.shape[1], dtype=np.int32)
    for b, col in enumerate(cols):
        syn ^= code_bits[b] * col
    for p_idx in range(r):
        syn ^= code_bits[id_bits + p_idx] << p_idx
    p_all = np.sum(code_bits[:n_bits], axis=0) & 1

    powers = (1 << np.arange(id_bits, dtype=np.int32))[:, None]
    led_ids = np.sum(code_bits[:id_bits] * powers, axis=0)
    code_ok = (syn == 0) & (p_all == 0) & (led_ids < total_leds)

    ys = ys[code_ok]
    xs = xs[code_ok]
    weights = weights[code_ok]
    led_ids = led_ids[code_ok]

    rad_sq = cluster_radius * cluster_radius
    detected: Dict[int, Tuple[float, float]] = {}
    for led_id in np.unique(led_ids):
        mask = led_ids == led_id
        lx = xs[mask].astype(np.float64)
        ly = ys[mask].astype(np.float64)
        lw = weights[mask].astype(np.float64)

        best_k = int(np.argmax(lw))
        bx, by = lx[best_k], ly[best_k]
        in_cluster = (lx - bx) ** 2 + (ly - by) ** 2 <= rad_sq

        if int(np.sum(in_cluster)) < min_pixels:
            continue

        in_w = float(lw[in_cluster].sum())
        tot_w = float(lw.sum())
        if in_w <= 0.0 or in_w < min_cluster_ratio * tot_w:
            continue

        cx = float(np.dot(lx[in_cluster], lw[in_cluster]) / in_w)
        cy = float(np.dot(ly[in_cluster], lw[in_cluster]) / in_w)
        detected[int(led_id)] = (cx, cy)

    return detected


def _hp_radius_for_shape(height: int, width: int) -> int:
    return min(15, max(8, int(round(max(height, width) / 64.0))))


def decode_frames(
    off_frame: np.ndarray,
    on_frame: np.ndarray,
    bit_hi_frames: Sequence[np.ndarray],
    bit_lo_frames: Sequence[np.ndarray],
    total_leds: int,
    *,
    min_on_diff: float = 2.0,
    min_bit_diff: float = 2.0,
    min_pixels: int = 1,
    max_cluster_std: float = 24.0,
    max_shift: int = 100,
) -> Dict[int, Tuple[float, float]]:
    """Decode per-LED 2D centroids from Extended-Hamming monochrome complementary frames.

    Uses per-frame integral-image high-pass filtering (canceling diffuse wash &
    regional room bounce), chained full-affine IRLS tracking (handling large
    handheld drift/roll/zoom without lock loss), anti-ringing positive-peak
    gating, and dominant-cluster extraction.
    """
    id_bits = num_id_bits(total_leds)
    n_bits = num_code_bits(total_leds)
    if len(bit_hi_frames) != n_bits or len(bit_lo_frames) != n_bits:
        raise ValueError(f"Expected {n_bits} bit frame pairs, got {len(bit_hi_frames)} and {len(bit_lo_frames)}")

    on_f = np.asarray(on_frame, dtype=np.float32)
    H, W = on_f.shape
    hp_r = _hp_radius_for_shape(H, W)
    hp_on = _highpass_frame(on_f, radius=hp_r, bg_weight=1.0)
    hp_on_sm = _box_blur_2d(hp_on, radius=1)

    ys, xs = np.nonzero(hp_on_sm >= max(2.0, min_on_diff))
    if ys.size == 0:
        return {}

    ref_xs, ref_ys, ref_w = _select_peak_anchors(hp_on, max(8.0, min_on_diff * 2.0))

    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    hi_vals = np.empty((n_bits, ys.size), dtype=np.float32)
    lo_vals = np.empty((n_bits, ys.size), dtype=np.float32)
    prev_aff: Optional[np.ndarray] = None

    for b in range(n_bits):
        hp_hi = _highpass_frame(np.asarray(bit_hi_frames[b], dtype=np.float32), radius=hp_r, bg_weight=1.0)
        aff_hi, _ = _estimate_affine_transform(
            hp_hi, ref_xs, ref_ys, ref_w, prev_affine=prev_aff, max_shift=max_shift
        )
        prev_aff = aff_hi

        hp_lo = _highpass_frame(np.asarray(bit_lo_frames[b], dtype=np.float32), radius=hp_r, bg_weight=1.0)
        aff_lo, _ = _estimate_affine_transform(
            hp_lo, ref_xs, ref_ys, ref_w, prev_affine=prev_aff, max_shift=max_shift
        )
        prev_aff = aff_lo

        hi_vals[b] = _sample_affine_smooth(hp_hi, ys_f, xs_f, aff_hi)
        lo_vals[b] = _sample_affine_smooth(hp_lo, ys_f, xs_f, aff_lo)

    return _aggregate_dominant_clusters(
        hi_vals,
        lo_vals,
        ys,
        xs,
        id_bits,
        total_leds,
        min_bit_diff=min_bit_diff,
        min_pixels=min_pixels,
        cluster_radius=max(6.0, max_cluster_std * 0.5),
    )


def decode_rg_frames(
    off_frame: np.ndarray,
    on_frame: np.ndarray,
    rg_hi_frames: Sequence[np.ndarray],
    rg_lo_frames: Sequence[np.ndarray],
    total_leds: int,
    *,
    min_on_diff: float = 2.0,
    min_bit_diff: float = 2.0,
    min_pixels: int = 1,
    max_cluster_std: float = 24.0,
    max_shift: int = 100,
) -> Dict[int, Tuple[float, float]]:
    """Decode per-LED 2D centroids from zero-blue RG 2-bit Extended Hamming frames."""
    id_bits = num_id_bits(total_leds)
    n_bits = num_code_bits(total_leds)
    n_groups = (n_bits + 1) // 2
    if len(rg_hi_frames) != n_groups or len(rg_lo_frames) != n_groups:
        raise ValueError(f"Expected {n_groups} RG frame pairs, got {len(rg_hi_frames)} and {len(rg_lo_frames)}")

    on_rgb = np.asarray(on_frame, dtype=np.float32)
    H, W = on_rgb.shape[:2]
    hp_r = _hp_radius_for_shape(H, W)

    hp_on_r = _highpass_frame(on_rgb[..., 0], radius=hp_r, bg_weight=1.0)
    hp_on_g = _highpass_frame(on_rgb[..., 1], radius=hp_r, bg_weight=1.0)
    hp_on_track = _highpass_frame(np.maximum(on_rgb[..., 0], on_rgb[..., 1]), radius=hp_r, bg_weight=1.0)
    hp_on_sm = _box_blur_2d(np.maximum(hp_on_r, hp_on_g), radius=1)

    ys, xs = np.nonzero(hp_on_sm >= max(2.0, min_on_diff))
    if ys.size == 0:
        return {}

    ref_xs, ref_ys, ref_w = _select_peak_anchors(hp_on_track, max(8.0, min_on_diff * 2.0))

    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    hi_vals = np.empty((n_bits, ys.size), dtype=np.float32)
    lo_vals = np.empty((n_bits, ys.size), dtype=np.float32)
    prev_aff: Optional[np.ndarray] = None

    for g in range(n_groups):
        hi_rgb = np.asarray(rg_hi_frames[g], dtype=np.float32)
        lo_rgb = np.asarray(rg_lo_frames[g], dtype=np.float32)

        hp_hi_tr = _highpass_frame(np.maximum(hi_rgb[..., 0], hi_rgb[..., 1]), radius=hp_r, bg_weight=1.0)
        aff_hi, _ = _estimate_affine_transform(
            hp_hi_tr, ref_xs, ref_ys, ref_w, prev_affine=prev_aff, max_shift=max_shift
        )
        prev_aff = aff_hi

        hp_lo_tr = _highpass_frame(np.maximum(lo_rgb[..., 0], lo_rgb[..., 1]), radius=hp_r, bg_weight=1.0)
        aff_lo, _ = _estimate_affine_transform(
            hp_lo_tr, ref_xs, ref_ys, ref_w, prev_affine=prev_aff, max_shift=max_shift
        )
        prev_aff = aff_lo

        for ch in range(2):
            bit_idx = g * 2 + ch
            if bit_idx >= n_bits:
                break
            hp_hi_c = _highpass_frame(hi_rgb[..., ch], radius=hp_r, bg_weight=1.0)
            hp_lo_c = _highpass_frame(lo_rgb[..., ch], radius=hp_r, bg_weight=1.0)
            hi_vals[bit_idx] = _sample_affine_smooth(hp_hi_c, ys_f, xs_f, aff_hi)
            lo_vals[bit_idx] = _sample_affine_smooth(hp_lo_c, ys_f, xs_f, aff_lo)

    return _aggregate_dominant_clusters(
        hi_vals,
        lo_vals,
        ys,
        xs,
        id_bits,
        total_leds,
        min_bit_diff=min_bit_diff,
        min_pixels=min_pixels,
        cluster_radius=max(6.0, max_cluster_std * 0.5),
    )


def decode_rgb_frames(
    off_frame: np.ndarray,
    on_frame: np.ndarray,
    rgb_hi_frames: Sequence[np.ndarray],
    rgb_lo_frames: Sequence[np.ndarray],
    total_leds: int,
    *,
    min_on_diff: float = 2.0,
    min_bit_diff: float = 2.0,
    min_pixels: int = 1,
    max_cluster_std: float = 24.0,
    max_shift: int = 100,
) -> Dict[int, Tuple[float, float]]:
    """Decode per-LED 2D centroids from RGB 3-bit-per-frame complementary images."""
    id_bits = num_id_bits(total_leds)
    n_bits = num_code_bits(total_leds)
    n_groups = (n_bits + 2) // 3
    if len(rgb_hi_frames) != n_groups or len(rgb_lo_frames) != n_groups:
        raise ValueError(f"Expected {n_groups} RGB frame pairs, got {len(rgb_hi_frames)} and {len(rgb_lo_frames)}")

    on_rgb = np.asarray(on_frame, dtype=np.float32)
    H, W = on_rgb.shape[:2]
    hp_r = _hp_radius_for_shape(H, W)

    hp_on_track = _highpass_frame(np.max(on_rgb, axis=-1), radius=hp_r, bg_weight=1.0)
    hp_on_sm = _box_blur_2d(hp_on_track, radius=1)

    ys, xs = np.nonzero(hp_on_sm >= max(2.0, min_on_diff))
    if ys.size == 0:
        return {}

    ref_xs, ref_ys, ref_w = _select_peak_anchors(hp_on_track, max(8.0, min_on_diff * 2.0))

    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    hi_vals = np.empty((n_bits, ys.size), dtype=np.float32)
    lo_vals = np.empty((n_bits, ys.size), dtype=np.float32)
    prev_aff: Optional[np.ndarray] = None

    for g in range(n_groups):
        hi_rgb = np.asarray(rgb_hi_frames[g], dtype=np.float32)
        lo_rgb = np.asarray(rgb_lo_frames[g], dtype=np.float32)
        aff_hi, _ = _estimate_affine_transform(
            _highpass_frame(np.max(hi_rgb, axis=-1), radius=hp_r, bg_weight=1.0),
            ref_xs,
            ref_ys,
            ref_w,
            prev_affine=prev_aff,
            max_shift=max_shift,
        )
        prev_aff = aff_hi
        aff_lo, _ = _estimate_affine_transform(
            _highpass_frame(np.max(lo_rgb, axis=-1), radius=hp_r, bg_weight=1.0),
            ref_xs,
            ref_ys,
            ref_w,
            prev_affine=prev_aff,
            max_shift=max_shift,
        )
        prev_aff = aff_lo

        for ch in range(3):
            bit_idx = g * 3 + ch
            if bit_idx >= n_bits:
                break
            hp_hi_c = _highpass_frame(hi_rgb[..., ch], radius=hp_r, bg_weight=1.0)
            hp_lo_c = _highpass_frame(lo_rgb[..., ch], radius=hp_r, bg_weight=1.0)
            hi_vals[bit_idx] = _sample_affine_smooth(hp_hi_c, ys_f, xs_f, aff_hi)
            lo_vals[bit_idx] = _sample_affine_smooth(hp_lo_c, ys_f, xs_f, aff_lo)

    return _aggregate_dominant_clusters(
        hi_vals,
        lo_vals,
        ys,
        xs,
        id_bits,
        total_leds,
        min_bit_diff=min_bit_diff,
        min_pixels=min_pixels,
        cluster_radius=max(6.0, max_cluster_std * 0.5),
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

    # Remove gross 3D spatial outliers (e.g. near-parallel 2-view depth blowups
    # that still pass reprojection checks) before final min/max vertical scaling.
    # Use median + IQR (25th-75th percentile) so even 5-15% outliers cannot hijack the scale.
    if len(aligned) >= 10:
        cx_c = float(np.median(aligned[:, 0]))
        cz_c = float(np.median(aligned[:, 2]))
        y_q25, y_med, y_q75 = np.percentile(aligned[:, 1], [25, 50, 75])
        y_iqr = max(float(y_q75 - y_q25), 1e-6)

        radii = np.hypot(aligned[:, 0] - cx_c, aligned[:, 2] - cz_c)
        r_q75 = float(np.percentile(radii, 75))
        max_r = max(3.0 * r_q75, 2.5 * y_iqr)
        keep = (np.abs(aligned[:, 1] - y_med) <= 3.0 * y_iqr) & (radii <= max_r)

        # Nearest-neighbor statistical outlier removal for isolated floating points
        kept_idx = np.flatnonzero(keep)
        if len(kept_idx) >= 10:
            pts_k = (aligned[kept_idx] - np.array([cx_c, y_med, cz_c], dtype=np.float64)) / y_iqr
            dists = np.linalg.norm(pts_k[:, None, :] - pts_k[None, :, :], axis=2)
            k_nn = min(5, len(kept_idx) - 1)
            # Self-distance (0.0) is always in the k_nn+1 smallest entries, so sum / k_nn is exact
            nn_mean = np.partition(dists, k_nn, axis=1)[:, : k_nn + 1].sum(axis=1) / k_nn
            med_nn = float(np.median(nn_mean))
            mad_nn = float(np.median(np.abs(nn_mean - med_nn)))
            nn_thresh = max(med_nn + 10.0 * 1.4826 * mad_nn, 5.5 * med_nn, 0.25)
            keep[kept_idx[nn_mean > nn_thresh]] = False

        if int(np.sum(keep)) >= 4:
            ids = [led_id for led_id, ok in zip(ids, keep) if ok]
            aligned = aligned[keep]

    # Center horizontally: for genuine 3D trees (>= 30 points), estimate the cone
    # trunk axis via Huber-IRLS circle-vs-height fit so wall-backed partial-arc
    # scans (~200 deg) don't bias (cx, cz) toward the front branches.
    med_x = float(np.median(aligned[:, 0]))
    med_z = float(np.median(aligned[:, 2]))
    cx, cz = med_x, med_z
    if len(aligned) >= 30:
        x_q25, x_q75 = np.percentile(aligned[:, 0], [25, 75])
        y_q25, y_med_c, y_q75 = np.percentile(aligned[:, 1], [25, 50, 75])
        z_q25, z_q75 = np.percentile(aligned[:, 2], [25, 75])
        iqr_x = float(x_q75 - x_q25)
        iqr_y = max(float(y_q75 - y_q25), 1e-6)
        iqr_z = float(z_q75 - z_q25)
        if iqr_x > 0.15 * iqr_y and iqr_z > 0.15 * iqr_y:
            u = aligned[:, 0] - med_x
            v = aligned[:, 2] - med_z
            yn = (aligned[:, 1] - y_med_c) / iqr_y
            r_q75_c = max(float(np.percentile(np.hypot(u, v), 75)), 1e-6)
            # Model: u^2 + v^2 ≈ 2*du*u + 2*dv*v + c0 + c1*yn + c2*yn^2
            A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u), yn, yn * yn])
            b = u * u + v * v
            w_irls = np.ones(len(u), dtype=np.float64)
            params = None
            for _ in range(5):
                Aw = A * w_irls[:, None]
                ATA = Aw.T @ A + 1e-8 * np.eye(5, dtype=np.float64)
                try:
                    params = np.linalg.solve(ATA, Aw.T @ b)
                except np.linalg.LinAlgError:
                    params = None
                    break
                res = np.abs(A @ params - b)
                delta = max(float(np.median(res)) * 1.5, 0.05 * r_q75_c * r_q75_c, 1e-6)
                w_irls = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
            if params is not None:
                du, dv = float(params[0]), float(params[1])
                shift = float(np.hypot(du, dv))
                max_shift = 0.45 * r_q75_c
                if shift > max_shift and shift > 1e-9:
                    scale_s = max_shift / shift
                    du *= scale_s
                    dv *= scale_s
                cx = med_x + du
                cz = med_z + dv

    y_min, y_max = float(aligned[:, 1].min()), float(aligned[:, 1].max())
    cy = 0.5 * (y_min + y_max)
    center = np.array([cx, cy, cz], dtype=np.float64)
    aligned -= center

    half_h = 0.5 * (y_max - y_min)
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

    min_parallax_rad = np.deg2rad(2.0)

    def _max_parallax_angle(X_pt: np.ndarray, obs_items) -> float:
        """Return the maximum pairwise viewing-ray angle (radians) across obs_items."""
        if len(obs_items) < 2:
            return 0.0
        rays = []
        for R, t, _, _ in obs_items:
            cam_c = -R.T @ t
            v = X_pt - cam_c
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                rays.append(v / n)
        if len(rays) < 2:
            return 0.0
        min_cos = 1.0
        for a in range(len(rays)):
            for b in range(a + 1, len(rays)):
                c = float(np.dot(rays[a], rays[b]))
                if c < min_cos:
                    min_cos = c
        return float(np.arccos(np.clip(min_cos, -1.0, 1.0)))

    def _triangulate_robust(obs_list):
        """Triangulate from obs_list = [(R, t, (xn, yn), f), ...], rejecting outlier & low-parallax views."""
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
                return X_all if _max_parallax_angle(X_all, inliers) >= min_parallax_rad else None

        if len(obs_list) == 2:
            if X_all is None:
                return None
            inliers, _ = _score_point(X_all)
            if len(inliers) == 2 and _max_parallax_angle(X_all, inliers) >= min_parallax_rad:
                return X_all
            return None

        # With >= 3 views, find best pairwise hypothesis and re-triangulate on all its inliers
        best_inliers = []
        best_err = float("inf")
        n_obs = len(obs_list)
        for a in range(n_obs):
            for b in range(a + 1, n_obs):
                X_pair = _triangulate_point_dlt(
                    [
                        (obs_list[a][0], obs_list[a][1], obs_list[a][2]),
                        (obs_list[b][0], obs_list[b][1], obs_list[b][2]),
                    ]
                )
                if X_pair is None:
                    continue
                inliers, err_sum = _score_point(X_pair)
                if len(inliers) > len(best_inliers) or (
                    len(inliers) == len(best_inliers) and err_sum < best_err
                ):
                    best_inliers = inliers
                    best_err = err_sum

        if len(best_inliers) < 2:
            return None
        X_ref = _triangulate_point_dlt([(R, t, uv) for R, t, uv, _ in best_inliers])
        if X_ref is None or _max_parallax_angle(X_ref, best_inliers) < min_parallax_rad:
            return None
        return X_ref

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
    failed_views = set()
    while len(registered_poses) + len(failed_views) < num_views_total:
        best_next = None
        best_shared_count = 0
        for v_idx in range(num_views_total):
            if v_idx in registered_poses or v_idx in failed_views:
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
            failed_views.add(best_next)
            continue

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
        cam_idx_arr = np.array(cam_idx_list, dtype=np.int32)
        pt_idx_arr = np.array(pt_idx_list, dtype=np.int32)
        obs_2d_arr = np.array(obs_2d_list, dtype=np.float64)
        mean_f = float(np.mean([focals[v] for v in reg_view_order]))
        huber_norm = (reproj_threshold_px * 0.5) / mean_f
        poses_list, X_arr = _bundle_adjustment(
            poses_list,
            X_arr,
            cam_idx_arr,
            pt_idx_arr,
            obs_2d_arr,
            huber_delta=huber_norm,
        )

        # Shared focal-length auto-calibration when camera focal length is unknown
        # (phone lenses vary from ~0.70 to ~1.10 * max(W, H)). Only runs with >= 3
        # views and >= 60 observations, and only accepts a new scale if it reduces
        # pixel-space Huber reprojection error by >= 3%.
        if (
            len(reg_view_order) >= 3
            and len(obs_2d_arr) >= 60
            and all(views[v].focal_length is None for v in reg_view_order)
        ):
            obs_focals = np.array([focals[reg_view_order[c]] for c in cam_idx_arr], dtype=np.float64)

            def _pixel_huber_cost(p_list, X_pts, f_scale: float) -> float:
                R_a = np.array([R for R, _ in p_list])
                t_a = np.array([t for _, t in p_list])
                Xc = np.einsum("kij,kj->ki", R_a[cam_idx_arr], X_pts[pt_idx_arr]) + t_a[cam_idx_arr]
                if np.any(Xc[:, 2] <= 1e-4):
                    return float("inf")
                scaled_obs = obs_2d_arr / f_scale
                ru = Xc[:, 0] / Xc[:, 2] - scaled_obs[:, 0]
                rv = Xc[:, 1] / Xc[:, 2] - scaled_obs[:, 1]
                err_px = np.hypot(ru, rv) * (obs_focals * f_scale)
                d = reproj_threshold_px * 0.5
                huber = np.where(err_px <= d, 0.5 * err_px * err_px, d * (err_px - 0.5 * d))
                return float(np.mean(huber))

            base_cost = _pixel_huber_cost(poses_list, X_arr, 1.0)
            best_scale = 1.0
            best_cost = base_cost
            best_sol = (poses_list, X_arr)

            for f_scale in (0.85, 0.92, 1.08, 1.18, 1.30):
                cand_poses, cand_X = _bundle_adjustment(
                    poses_list,
                    X_arr,
                    cam_idx_arr,
                    pt_idx_arr,
                    obs_2d_arr / f_scale,
                    huber_delta=huber_norm / f_scale,
                    max_iters=15,
                )
                c_cost = _pixel_huber_cost(cand_poses, cand_X, f_scale)
                if c_cost < best_cost:
                    best_cost = c_cost
                    best_scale = f_scale
                    best_sol = (cand_poses, cand_X)

            if best_scale != 1.0 and best_cost < 0.97 * base_cost:
                poses_list, X_arr = _bundle_adjustment(
                    best_sol[0],
                    best_sol[1],
                    cam_idx_arr,
                    pt_idx_arr,
                    obs_2d_arr / best_scale,
                    huber_delta=huber_norm / best_scale,
                    max_iters=15,
                )
                for v_idx in range(num_views_total):
                    focals[v_idx] *= best_scale
                    norm_views[v_idx] = {
                        lid: (xn / best_scale, yn / best_scale) for lid, (xn, yn) in norm_views[v_idx].items()
                    }
                for slot_c, v_idx in enumerate(reg_view_order):
                    registered_poses[v_idx] = poses_list[slot_c]
                for slot_p, led_id in enumerate(led_order):
                    points_3d[led_id] = X_arr[slot_p]

                # Retry any views that failed PnP under the uncalibrated focal length
                newly_added = False
                for v_idx in sorted(failed_views):
                    shared_ids = [k for k in norm_views[v_idx] if k in points_3d]
                    if len(shared_ids) < 6:
                        continue
                    pts3d_arr = np.array([points_3d[k] for k in shared_ids], dtype=np.float64)
                    pts2d_arr = np.array([norm_views[v_idx][k] for k in shared_ids], dtype=np.float64)
                    thresh_norm = (reproj_threshold_px * 1.5) / focals[v_idx]
                    pnp_res = _estimate_pnp_ransac(pts3d_arr, pts2d_arr, thresh_norm, rng)
                    if pnp_res is not None:
                        registered_poses[v_idx] = (pnp_res[0], pnp_res[1])
                        newly_added = True

                if newly_added:
                    _triangulate_all_visible()
                    reg_view_order = sorted(registered_poses.keys())
                    view_to_slot = {v_idx: slot for slot, v_idx in enumerate(reg_view_order)}
                    poses_list = [registered_poses[v_idx] for v_idx in reg_view_order]
                    led_order = sorted(points_3d.keys())
                    led_to_slot = {led_id: slot for slot, led_id in enumerate(led_order)}
                    X_arr = np.array([points_3d[led_id] for led_id in led_order], dtype=np.float64)
                    c_list, p_list_idx, o_list = [], [], []
                    for v_idx in reg_view_order:
                        R, t = registered_poses[v_idx]
                        f = focals[v_idx]
                        sc = view_to_slot[v_idx]
                        for lid, (xn, yn) in norm_views[v_idx].items():
                            if lid not in led_to_slot:
                                continue
                            Xc = R @ points_3d[lid] + t
                            if Xc[2] <= 1e-4:
                                continue
                            if float(np.hypot(Xc[0] / Xc[2] - xn, Xc[1] / Xc[2] - yn)) * f <= reproj_threshold_px * 3.0:
                                c_list.append(sc)
                                p_list_idx.append(led_to_slot[lid])
                                o_list.append((xn, yn))
                    if o_list:
                        huber_new = (reproj_threshold_px * 0.5) / float(
                            np.mean([focals[v] for v in reg_view_order])
                        )
                        poses_list, X_arr = _bundle_adjustment(
                            poses_list,
                            X_arr,
                            np.array(c_list, dtype=np.int32),
                            np.array(p_list_idx, dtype=np.int32),
                            np.array(o_list, dtype=np.float64),
                            huber_delta=huber_new,
                            max_iters=20,
                        )

        for slot_c, v_idx in enumerate(reg_view_order):
            registered_poses[v_idx] = poses_list[slot_c]
        for slot_p, led_id in enumerate(led_order):
            points_3d[led_id] = X_arr[slot_p]

        # Re-triangulate any LEDs observed in >= 2 registered views that missed pre-BA thresholds
        all_visible_leds = set()
        for v_idx in reg_view_order:
            all_visible_leds.update(norm_views[v_idx].keys())
        for led_id in all_visible_leds:
            if led_id in points_3d:
                continue
            obs = [
                (registered_poses[v_idx][0], registered_poses[v_idx][1], norm_views[v_idx][led_id], focals[v_idx])
                for v_idx in reg_view_order
                if led_id in norm_views[v_idx]
            ]
            if len(obs) >= 2:
                X_recovered = _triangulate_robust(obs)
                if X_recovered is not None:
                    points_3d[led_id] = X_recovered

    # Step 4: Final outlier filtering (reprojection + minimum parallax) & error metrics
    final_points: Dict[int, np.ndarray] = {}
    per_led_views: Dict[int, int] = {}
    all_errors_px: List[float] = []

    for led_id in sorted(points_3d.keys()):
        X_pt = points_3d[led_id]
        led_errs = []
        inlier_obs = []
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
                inlier_obs.append((R, t, (xn, yn), focals[v_idx]))
        if len(led_errs) >= 2 and _max_parallax_angle(X_pt, inlier_obs) >= min_parallax_rad:
            final_points[led_id] = X_pt
            per_led_views[led_id] = len(led_errs)
            all_errors_px.extend(led_errs)

    coords_out, cam_positions = _align_and_scale_tree(
        final_points, poses_list, target_half_height=target_half_height
    )
    per_led_views = {led_id: per_led_views[led_id] for led_id in coords_out}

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
