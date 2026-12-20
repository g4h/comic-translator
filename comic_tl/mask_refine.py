from __future__ import annotations

import cv2
import numpy as np


def refine_erase_mask(
    crop_rgb: np.ndarray,
    ctd_crop: np.ndarray | None,
    text_region: np.ndarray,
    ring_bg: np.ndarray,
    mode: str = "auto",
) -> np.ndarray | None:
    """Build a tight glyph-level erase mask inside text_region to preserve surrounding artwork.

    Returns a boolean mask matching crop_rgb.shape[:2], or None to fall back to the legacy mask.
    """
    if mode != "auto":
        return None
    ch, cw = crop_rgb.shape[:2]
    tr_area = int(text_region.sum())
    if ch < 8 or cw < 8 or tr_area < 24:
        return None

    base_mask: np.ndarray | None = None
    if ctd_crop is not None and ctd_crop.shape[:2] == (ch, cw):
        ctd_bin = (ctd_crop > 64) & text_region
        if ctd_bin.sum() >= 0.08 * tr_area:
            base_mask = ctd_bin

    if base_mask is None:
        dist = np.sqrt(((crop_rgb.astype(np.float32) - ring_bg.astype(np.float32)) ** 2).sum(axis=2))
        fg = (dist > 50.0) & text_region
        if fg.sum() < 12:
            return None
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
        keep = np.zeros(n, dtype=bool)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 4:
                continue
            touches = x <= 1 or y <= 1 or x + w >= cw - 1 or y + h >= ch - 1
            if touches and area > 0.35 * tr_area:
                continue
            keep[i] = True
        cand = keep[lab]
        if cand.sum() < 12:
            return None
        base_mask = cand

    # Adaptive dilation radius from median connected-component height
    n2, _, stats2, _ = cv2.connectedComponentsWithStats(base_mask.astype(np.uint8), 8)
    heights = [
        int(stats2[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, n2)
        if int(stats2[i, cv2.CC_STAT_AREA]) >= 6
    ]
    med_h = float(np.median(heights)) if heights else 24.0
    r = int(np.clip(round(0.08 * med_h), 2, 6))
    if med_h >= 40.0:
        r = min(7, r + 1)

    # Slightly expand if a dark drop shadow is present just down-right of the glyphs
    if ch > 6 and cw > 6:
        shifted = np.zeros_like(base_mask)
        shifted[2:, 2:] = base_mask[:-2, :-2]
        sh_zone = shifted & ~base_mask & text_region
        if sh_zone.sum() >= 16:
            bg_lum = 0.299 * float(ring_bg[0]) + 0.587 * float(ring_bg[1]) + 0.114 * float(ring_bg[2])
            sh_px = crop_rgb[sh_zone].astype(np.float32)
            sh_lum = 0.299 * sh_px[:, 0] + 0.587 * sh_px[:, 1] + 0.114 * sh_px[:, 2]
            if float((sh_lum < bg_lum - 35.0).mean()) >= 0.40:
                r = min(7, r + 1)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    refined = cv2.dilate(base_mask.astype(np.uint8), k, iterations=1).astype(bool)

    # Allow minimal halo around text_region (for thick outlines/drop-shadows) without wiping artwork
    k_bound = np.ones((5, 5), np.uint8)
    allowed = cv2.dilate(text_region.astype(np.uint8), k_bound, iterations=1).astype(bool)
    refined = refined & allowed

    # Safety valve: fall back to legacy mask if suspiciously tiny or huge
    ref_area = int(refined.sum())
    if ref_area < 0.04 * tr_area or ref_area > 0.62 * (ch * cw):
        return None
    return refined
