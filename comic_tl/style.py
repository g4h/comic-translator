from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np


@dataclass
class BlockStyle:
    fg: tuple[int, int, int] | None = None
    fg_conf: float = 0.0
    stroke: tuple[int, int, int] | None = None
    stroke_width: float = 0.0
    has_shadow: bool = False
    align: Literal["center", "left", "right"] = "center"
    angle_deg: float = 0.0
    font_class: Literal["dialogue", "caption", "shout", "sfx", "title"] = "dialogue"
    source: str = "estimated"  # estimated | override


def _snap_neutral_color(rgb: np.ndarray) -> tuple[int, int, int]:
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(1.0, mx)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if sat < 0.38 and lum < 92.0:
        return (17, 17, 17)
    if sat < 0.25 and lum > 195.0:
        return (250, 250, 250)
    return (int(round(np.clip(r, 0, 255))), int(round(np.clip(g, 0, 255))), int(round(np.clip(b, 0, 255))))


def _color_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a.astype(np.float32) - b.astype(np.float32)) ** 2).sum(axis=-1))


def _estimate_bg_color(crop: np.ndarray, ctd_crop: np.ndarray | None, meta: dict[str, Any] | None) -> np.ndarray:
    if meta and isinstance(meta.get("bg"), (list, tuple)) and len(meta["bg"]) == 3:
        return np.array([float(v) for v in meta["bg"]], dtype=np.float32)
    if ctd_crop is not None and ctd_crop.shape[:2] == crop.shape[:2]:
        bg_px = crop[ctd_crop < 72]
        if len(bg_px) >= 24:
            return np.median(bg_px.reshape(-1, 3).astype(np.float32), axis=0)
    # Border ring fallback
    ch, cw = crop.shape[:2]
    ring = np.concatenate([
        crop[0, :].reshape(-1, 3),
        crop[ch - 1, :].reshape(-1, 3),
        crop[:, 0].reshape(-1, 3),
        crop[:, cw - 1].reshape(-1, 3),
    ], axis=0)
    return np.median(ring.astype(np.float32), axis=0)


def _estimate_stroke_and_shadow(
    crop: np.ndarray,
    glyph: np.ndarray,
    bg: np.ndarray,
    fg_rgb: np.ndarray,
) -> tuple[tuple[int, int, int] | None, float, bool]:
    """Detect outline stroke color/width and down-right drop shadow on text_free blocks.

    Checks BOTH outside the glyph ring (when CTD mask is tight) and along the glyph boundary
    (when glyph mask already includes the outline pixels, e.g. color-distance fallback).
    """
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    d_out = cv2.dilate(glyph.astype(np.uint8), k_out, iterations=1).astype(bool)
    d_in = cv2.dilate(glyph.astype(np.uint8), k_in, iterations=1).astype(bool)
    ring = d_out & ~d_in

    all_d_bg = _color_dist(crop, bg)
    all_d_fg = _color_dist(crop, fg_rgb)
    # Candidate zone: outer halo ring + inner glyph pixels (captures outline even if included in glyph)
    stroke_zone = (ring | glyph) & (all_d_bg > 42.0) & (all_d_fg > 55.0)

    ring_cnt = max(1, int(ring.sum()))
    glyph_cnt = max(1, int(glyph.sum()))
    cand_px = crop[stroke_zone].astype(np.float32)

    stroke_col: tuple[int, int, int] | None = None
    stroke_w = 0.0
    if len(cand_px) >= 24 and (
        (len(cand_px) / float(ring_cnt)) >= 0.16
        or (len(cand_px) / float(glyph_cnt)) >= 0.18
    ):
        med = np.median(cand_px, axis=0)
        cand_col = _snap_neutral_color(med)
        d_sc_bg = float(_color_dist(np.array(cand_col, dtype=np.float32), bg))
        d_sc_fg = float(_color_dist(np.array(cand_col, dtype=np.float32), fg_rgb))
        # Reject faint background-bleed outlines; require a genuine high-contrast stroke
        if d_sc_bg >= 75.0 and d_sc_fg >= 95.0:
            stroke_col = cand_col
            med_dist = cv2.distanceTransform(stroke_zone.astype(np.uint8), cv2.DIST_L2, 3)
            pos = med_dist[med_dist > 0]
            if len(pos) > 0:
                est_w = float(np.percentile(pos, 85)) * 1.4
                stroke_w = float(np.clip(est_w, 1.0, 4.0))
            else:
                stroke_w = 2.0

    # Down-right offset shadow check (shifted +3px, +3px relative to glyph)
    H, W = glyph.shape
    has_shadow = False
    if H > 8 and W > 8:
        shifted = np.zeros_like(glyph)
        shifted[3:, 3:] = glyph[:-3, :-3]
        shadow_zone = shifted & ~d_in
        if shadow_zone.sum() >= 18:
            sh_px = crop[shadow_zone].astype(np.float32)
            bg_lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
            sh_lum = 0.299 * sh_px[:, 0] + 0.587 * sh_px[:, 1] + 0.114 * sh_px[:, 2]
            if float((sh_lum < bg_lum - 38.0).mean()) >= 0.45:
                has_shadow = True

    return stroke_col, stroke_w, has_shadow


def _estimate_caption_align(glyph: np.ndarray) -> Literal["center", "left", "right"]:
    """Estimate left/right/center alignment from horizontal line projections on rectangular captions."""
    H, W = glyph.shape
    if H < 18 or W < 24:
        return "left"
    row_proj = glyph.sum(axis=1).astype(np.float32)
    peak = float(row_proj.max())
    if peak < 3.0:
        return "left"
    active = row_proj > (0.08 * peak)
    diffs = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]

    bands = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 5]
    if len(bands) < 2:
        return "center"

    lefts: list[float] = []
    rights: list[float] = []
    centers: list[float] = []
    for s, e in bands:
        xs = np.where(glyph[s:e, :].any(axis=0))[0]
        if len(xs) < 3:
            continue
        lm = float(xs[0])
        rm = float(W - 1 - xs[-1])
        lefts.append(lm)
        rights.append(rm)
        centers.append((xs[0] + xs[-1]) * 0.5)

    if len(centers) < 2:
        return "left"

    c_std = float(np.std(centers)) / float(W)
    l_std = float(np.std(lefts)) / float(W)
    r_std = float(np.std(rights)) / float(W)
    mean_diff = float(np.mean(lefts) - np.mean(rights)) / float(W)

    if c_std < 0.06 and abs(mean_diff) < 0.08:
        return "center"
    if l_std + 0.03 < r_std and mean_diff < -0.02:
        return "left"
    if r_std + 0.03 < l_std and mean_diff > 0.02:
        return "right"
    return "left" if np.mean(lefts) <= np.mean(rights) else "right"


def _estimate_single_line_angle(glyph: np.ndarray, rotation_max_deg: float) -> float:
    """Estimate text tilt ONLY for single-line text_free blocks via minAreaRect."""
    H, W = glyph.shape
    if glyph.sum() < 60 or H < 10 or W < 24:
        return 0.0
    if (W / float(max(1, H))) < 1.6:
        return 0.0

    ys, xs = np.where(glyph)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    if len(pts) < 40:
        return 0.0
    (_, _), (rw, rh), raw_angle = cv2.minAreaRect(pts)
    if rw <= 0 or rh <= 0:
        return 0.0

    # Normalize angle to [-45, 45] along the long axis of the text line
    if rw < rh:
        major, minor = rh, rw
        angle = raw_angle - 90.0 if raw_angle > 0 else raw_angle + 90.0
    else:
        major, minor = rw, rh
        angle = raw_angle

    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0

    # Require clearly elongated single-line text geometry
    if (major / max(1.0, minor)) < 2.2:
        return 0.0
    abs_a = abs(angle)
    if abs_a < 5.0 or abs_a > float(rotation_max_deg):
        return 0.0
    # Reject multi-line blocks: after de-rotating, check vertical row projection has 1 main band
    M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), angle, 1.0)
    rot = cv2.warpAffine(glyph.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    rproj = rot.sum(axis=1).astype(np.float32)
    rpeak = float(rproj.max())
    if rpeak > 0:
        active = rproj > (0.15 * rpeak)
        diffs = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
        n_bands = int(np.sum(diffs == 1))
        if n_bands >= 2:
            # Verify bands are genuinely separated (not a 1px dip)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            real_bands = [b for b in zip(starts, ends) if (b[1] - b[0]) >= max(4, int(minor * 0.25))]
            if len(real_bands) >= 2:
                return 0.0

    return round(float(angle), 2)


def _apply_style_override(base: BlockStyle, ov: dict[str, Any]) -> BlockStyle:
    fg = base.fg
    if isinstance(ov.get("fg"), (list, tuple)) and len(ov["fg"]) == 3:
        fg = (int(ov["fg"][0]), int(ov["fg"][1]), int(ov["fg"][2]))
    stroke = base.stroke
    if ov.get("stroke") is None and "stroke" in ov:
        stroke = None
    elif isinstance(ov.get("stroke"), (list, tuple)) and len(ov["stroke"]) == 3:
        stroke = (int(ov["stroke"][0]), int(ov["stroke"][1]), int(ov["stroke"][2]))
    return BlockStyle(
        fg=fg,
        fg_conf=1.0 if fg is not None else base.fg_conf,
        stroke=stroke,
        stroke_width=float(ov.get("stroke_width", base.stroke_width)),
        has_shadow=bool(ov.get("has_shadow", base.has_shadow)),
        align=ov.get("align", base.align) if ov.get("align") in ("center", "left", "right") else base.align,
        angle_deg=float(ov.get("angle_deg", base.angle_deg)),
        font_class=ov.get("font_class", base.font_class)
        if ov.get("font_class") in ("dialogue", "caption", "shout", "sfx", "title")
        else base.font_class,
        source="override",
    )


def estimate_block_style(
    orig_rgb: np.ndarray,
    blk: dict[str, Any],
    page_ctd_mask: np.ndarray | None = None,
    meta: dict[str, Any] | None = None,
    rotation_max_deg: float = 25.0,
) -> BlockStyle:
    """Estimate foreground color, outline stroke, shadow, alignment, tilt, and font class from orig_rgb.

    Intended to be called AFTER inpaint_block (using the unmodified orig_rgb + returned meta).
    """
    H, W = orig_rgb.shape[:2]
    tx0, ty0, tx1, ty1 = [int(v) for v in blk["text_box"]]
    pad = 4
    x0, y0 = max(0, tx0 - pad), max(0, ty0 - pad)
    x1, y1 = min(W, tx1 + pad), min(H, ty1 + pad)

    kind = (meta or {}).get("kind", blk.get("kind", "text_free"))
    bh = max(1, ty1 - ty0)
    if kind == "recap":
        fclass: Literal["dialogue", "caption", "shout", "sfx", "title"] = "caption"
    elif kind == "bubble":
        fclass = "shout" if (bh / float(max(1, H)) > 0.085 and len(blk.get("en", "")) <= 24) else "dialogue"
    elif kind == "fill":
        fclass = "sfx"
    else:
        fclass = "title" if (bh / float(max(1, H)) > 0.032) else "sfx"

    base = BlockStyle(
        fg=None,
        fg_conf=0.0,
        stroke=None,
        stroke_width=0.0,
        has_shadow=False,
        align="center" if kind == "bubble" else ("left" if kind == "recap" else "center"),
        angle_deg=0.0,
        font_class=fclass,
        source="estimated",
    )

    if x1 - x0 < 6 or y1 - y0 < 6:
        ov = (blk.get("opt") or {}).get("style")
        return _apply_style_override(base, ov) if isinstance(ov, dict) else base

    crop = orig_rgb[y0:y1, x0:x1]
    ctd_crop = page_ctd_mask[y0:y1, x0:x1] if page_ctd_mask is not None else None
    bg = _estimate_bg_color(crop, ctd_crop, meta)
    dist = _color_dist(crop, bg)

    # Extract glyph mask (prefer CTD mask inside ROI when rich enough)
    glyph: np.ndarray | None = None
    if ctd_crop is not None and ctd_crop.shape[:2] == crop.shape[:2]:
        g_ctd = ctd_crop > 96
        if g_ctd.sum() >= 25:
            glyph = g_ctd
    if glyph is None:
        glyph = dist > 55.0

    g_cnt = int(glyph.sum())
    if g_cnt >= 20:
        g_px = crop[glyph].astype(np.float32)
        g_dist = dist[glyph]
        # Top 30% pixels farthest from background avoid anti-aliased edge bleeding
        thr = float(np.percentile(g_dist, 70))
        core_mask = g_dist >= thr
        core_px = g_px[core_mask] if core_mask.sum() >= 6 else g_px
        fg_med = np.median(core_px, axis=0)
        fg_rgb = _snap_neutral_color(fg_med)
        sep = float(np.median(g_dist[core_mask])) if core_mask.sum() >= 6 else float(np.median(g_dist))
        fg_conf = float(np.clip((sep - 25.0) / 80.0, 0.0, 1.0)) * float(np.clip(g_cnt / 80.0, 0.3, 1.0))
        base.fg = fg_rgb
        base.fg_conf = round(fg_conf, 3)

        # Stroke & shadow ONLY for genuinely non-flat text_free / fill (never auto-stroke speech bubbles or caption boxes!)
        if kind in ("text_free", "fill") and not (meta or {}).get("is_flat", False):
            # Check local flatness around bg: flat-ish narration boxes must stay crisp without fake strokes
            local_flatness = float((dist < 48.0).mean())
            if local_flatness < 0.55:
                sc, sw, sh = _estimate_stroke_and_shadow(crop, glyph, bg, np.array(fg_rgb, dtype=np.float32))
                base.stroke = sc
                base.stroke_width = round(sw, 2)
                base.has_shadow = sh

        # Source alignment ONLY for recap / rectangular captions (speech bubbles stay centered)
        if kind == "recap":
            base.align = _estimate_caption_align(glyph)

        # Rotation ONLY for single-line text_free
        if kind == "text_free":
            base.angle_deg = _estimate_single_line_angle(glyph, rotation_max_deg=rotation_max_deg)

    ov = (blk.get("opt") or {}).get("style")
    if isinstance(ov, dict):
        return _apply_style_override(base, ov)
    return base
