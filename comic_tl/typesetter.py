from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from comic_tl.config import TypesetterConfig
from comic_tl.fonts import load_font, resolve_font_path

FORBID_START = set("，。、！？；：”’）》」』…—·,.!?;:)")
FORBID_END = set("“‘（《「『(")


def tokenize(text: str) -> list[str]:
    """Split into unbreakable tokens: runs of ASCII alnum/punctuation, atomic ——/……, or single CJK chars."""
    tokens: list[str] = []
    buf = ""
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isascii() and (ch.isalnum() or ch in "'-./#"):
            buf += ch
            i += 1
        else:
            if buf:
                tokens.append(buf)
                buf = ""
            if text[i : i + 2] in ("——", "……"):
                tokens.append(text[i : i + 2])
                i += 2
            else:
                tokens.append(ch)
                i += 1
    if buf:
        tokens.append(buf)
    return tokens


def _wrap_into_capacities(
    draw: ImageDraw.ImageDraw,
    tokens: list[str],
    font: ImageFont.FreeTypeFont,
    capacities: list[float],
) -> list[str] | None:
    """Wrap tokens sequentially into per-line max widths; return None if overflow."""
    n = len(capacities)
    if n == 0:
        return None
    lines: list[list[str]] = [[] for _ in range(n)]
    line_w = [0.0] * n
    li = 0

    for tok in tokens:
        if tok == "\n":
            li += 1
            if li >= n:
                return None
            continue

        tw = draw.textlength(tok, font=font)
        while li < n:
            max_w = capacities[li]
            cur = lines[li]
            if not cur:
                if tw <= max_w + 2.0:
                    cur.append(tok)
                    line_w[li] = tw
                    break
                else:
                    return None
            if line_w[li] + tw <= max_w:
                cur.append(tok)
                line_w[li] += tw
                break
            else:
                if tok in FORBID_START and line_w[li] + tw <= max_w + 2.0:
                    cur.append(tok)
                    line_w[li] += tw
                    li += 1
                    break
                if tok in FORBID_START:
                    # Proper CJK Kinsoku (避头点): pull the preceding token down with the punctuation
                    if len(cur) >= 2 and li + 1 < n:
                        carry_p: list[str] = [cur.pop()]
                        while cur and cur[-1] in FORBID_END:
                            carry_p.insert(0, cur.pop())
                        carry_p.append(tok)
                        li += 1
                        lines[li].extend(carry_p)
                        line_w[li] = sum(draw.textlength(t, font=font) for t in lines[li])
                        break
                    return None
                carry: list[str] = []
                while cur and cur[-1] in FORBID_END:
                    carry.insert(0, cur.pop())
                li += 1
                if li >= n:
                    return None
                lines[li].extend(carry)
                line_w[li] = sum(draw.textlength(t, font=font) for t in lines[li])
                continue
        else:
            return None

    out = ["".join(c).strip() for c in lines]
    out = [ln for ln in out if ln]
    return out or None


def _apply_box_scale(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    is_rect: bool,
    box_scale: float,
    W: int,
    H: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Scale active mask area around its centroid according to opt['box_scale']."""
    if abs(box_scale - 1.0) < 1e-3:
        return mask, bbox
    bx0, by0, bx1, by1 = bbox
    if box_scale > 1.0 and is_rect:
        cx = (bx0 + bx1) * 0.5
        cy = (by0 + by1) * 0.5
        hw = (bx1 - bx0) * 0.5 * box_scale
        hh = (by1 - by0) * 0.5 * box_scale
        nx0, ny0 = max(0, int(round(cx - hw))), max(0, int(round(cy - hh)))
        nx1, ny1 = min(W, int(round(cx + hw))), min(H, int(round(cy + hh)))
        if nx1 - nx0 >= 8 and ny1 - ny0 >= 8:
            return np.ones((ny1 - ny0, nx1 - nx0), dtype=bool), (nx0, ny0, nx1, ny1)
        return mask, bbox
    if box_scale < 1.0:
        ys, xs = np.where(mask)
        if len(xs) > 0:
            cx = (xs.min() + xs.max()) * 0.5
            cy = (ys.min() + ys.max()) * 0.5
            hw = max(6.0, (xs.max() - xs.min() + 1) * 0.5 * box_scale)
            hh = max(6.0, (ys.max() - ys.min() + 1) * 0.5 * box_scale)
            yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
            shrunk = mask & (np.abs(xx - cx) <= hw) & (np.abs(yy - cy) <= hh)
            if shrunk.sum() >= 36:
                return shrunk, bbox
    return mask, bbox


def _margin_preset_params(preset: str, margin_ratio: float) -> tuple[float, int, int, float, int, int, float, int, int]:
    """Return (ell_ratio, ell_lo, ell_hi, rx_ratio, rx_lo, rx_hi, ry_ratio, ry_lo, ry_hi)."""
    if preset == "tight":
        return (0.042, 5, 11, 0.032, 5, 10, 0.040, 4, 9)
    if preset == "wide":
        return (0.082, 10, 22, 0.075, 12, 24, 0.095, 10, 20)
    # standard (balanced large readable text + clean breathing room)
    return (max(0.050, min(0.075, margin_ratio)), 7, 15, 0.045, 7, 14, 0.055, 6, 12)


def _build_usable_mask(
    arr_rgb: np.ndarray,
    blk: dict[str, Any],
    meta: dict[str, Any],
    margin_ratio: float,
    margin_preset: str = "standard",
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """Return eroded boolean mask of usable interior, its page bbox (x0,y0,x1,y1), and is_rect."""
    H, W = arr_rgb.shape[:2]
    tx0, ty0, tx1, ty1 = blk["text_box"]
    kind = meta.get("kind", blk.get("kind", "text_free"))
    opt = {**(blk.get("opt") or {}), **(meta.get("opt") or {})}
    box_scale = float(opt.get("box_scale", 1.0))

    if (
        kind == "bubble"
        and opt.get("center") != "box"
        and meta.get("interior_mask") is not None
        and meta.get("interior_bbox") is not None
    ):
        interior = meta["interior_mask"]
        gx0, gy0, gx1, gy1 = meta["interior_bbox"]
        ys, xs = np.where(interior)
        if len(xs) > 0:
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            t_area = max(1, (tx1 - tx0) * (ty1 - ty0))
            rectangularity = interior.sum() / float(max(1, bw * bh))
            is_rect = rectangularity > 0.84
            er_r, er_lo, er_hi, rx_r, rx_lo, rx_hi, ry_r, ry_lo, ry_hi = _margin_preset_params(margin_preset, margin_ratio)
            if not is_rect:
                margin = max(er_lo, min(er_hi, int(round(min(bw, bh) * er_r))))
                k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
                min_keep = 0.25 * t_area
            else:
                mx = max(rx_lo, min(rx_hi, int(round(bw * rx_r))))
                my = max(ry_lo, min(ry_hi, int(round(bh * ry_r))))
                k_er = np.ones((2 * my + 1, 2 * mx + 1), np.uint8)
                min_keep = 0.18 * t_area
            eroded = cv2.erode(
                interior.astype(np.uint8),
                k_er,
                iterations=1,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(bool)
            if eroded.sum() < min_keep:
                if not is_rect:
                    m2 = max(5, int(round(margin * 0.70)))
                    k_er2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m2 + 1, 2 * m2 + 1))
                else:
                    mx2 = max(5, int(round(mx * 0.70)))
                    my2 = max(4, int(round(my * 0.70)))
                    k_er2 = np.ones((2 * my2 + 1, 2 * mx2 + 1), np.uint8)
                eroded = cv2.erode(
                    interior.astype(np.uint8),
                    k_er2,
                    iterations=1,
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                ).astype(bool)
            if eroded.sum() >= min_keep:
                eroded, bbox = _apply_box_scale(eroded, (gx0, gy0, gx1, gy1), is_rect, box_scale, W, H)
                return eroded, bbox, is_rect

    # Solid fill panel override: inset 8px rectangle inside text_box
    if kind == "fill":
        inset_x = min(8, max(0, (tx1 - tx0 - 12) // 2))
        inset_y = min(8, max(0, (ty1 - ty0 - 12) // 2))
        x0, y0 = max(0, tx0 + inset_x), max(0, ty0 + inset_y)
        x1, y1 = min(W, tx1 - inset_x), min(H, ty1 - inset_y)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        mask = np.ones((ch, cw), dtype=bool)
        mask, bbox = _apply_box_scale(mask, (x0, y0, x1, y1), True, box_scale, W, H)
        return mask, bbox, True

    # Fallback rectangle for text_free, recap, or thin/tiny bubble
    if kind == "recap":
        x0, y0 = max(0, tx0 - 2), max(0, ty0 - 2)
        x1, y1 = min(W, tx1 + 2), min(H, ty1 + 2)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        mask = np.ones((ch, cw), dtype=bool)
        mask, bbox = _apply_box_scale(mask, (x0, y0, x1, y1), True, box_scale, W, H)
        return mask, bbox, True

    # Fallback strictly inside text_box (never expand outward onto bubble/caption borders)
    if kind == "bubble":
        x0, y0 = max(0, tx0), max(0, ty0)
        x1, y1 = min(W, tx1), min(H, ty1)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        yy, xx = np.ogrid[:ch, :cw]
        cx, cy = cw / 2.0, ch / 2.0
        rx, ry = max(4.0, cw * 0.43), max(4.0, ch * 0.43)
        mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        is_rect = False
    elif meta.get("is_flat", False):
        inset_x = min(5, max(2, (tx1 - tx0) // 36))
        inset_y = min(4, max(2, (ty1 - ty0) // 32))
        if (tx1 - tx0 - 2 * inset_x) < 12:
            inset_x = max(0, (tx1 - tx0 - 12) // 2)
        if (ty1 - ty0 - 2 * inset_y) < 12:
            inset_y = max(0, (ty1 - ty0 - 12) // 2)
        x0, y0 = max(0, tx0 + inset_x), max(0, ty0 + inset_y)
        x1, y1 = min(W, tx1 - inset_x), min(H, ty1 - inset_y)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        mask = np.ones((ch, cw), dtype=bool)
        is_rect = True
    else:
        x0, y0 = max(0, tx0), max(0, ty0)
        x1, y1 = min(W, tx1), min(H, ty1)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        mask = np.ones((ch, cw), dtype=bool)
        is_rect = True
    mask, bbox = _apply_box_scale(mask, (x0, y0, x1, y1), is_rect, box_scale, W, H)
    return mask, bbox, is_rect


def _span_at_band(mask: np.ndarray, y0: int, y1: int) -> tuple[float, float] | None:
    ch, cw = mask.shape
    ya = max(0, min(ch - 1, y0))
    yb = max(ya + 1, min(ch, y1))
    band = mask[ya:yb, :]
    if band.size == 0:
        return None
    col_ok = band.mean(axis=0) >= 0.85
    xs = np.where(col_ok)[0]
    if len(xs) < 8:
        return None
    diffs = np.diff(np.concatenate(([0], col_ok.astype(np.int8), [0])))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    best = int(np.argmax(ends - starts))
    return float(starts[best]), float(ends[best])


def _balance_wrapped_lines(
    draw: ImageDraw.ImageDraw,
    tokens: list[str],
    font: ImageFont.FreeTypeFont,
    caps: list[float],
    lines: list[str],
    is_rect: bool,
) -> list[str]:
    """Rebalance ragged/orphan last lines without increasing line count."""
    n_lines = len(lines)
    if n_lines < 2:
        return lines
    widths = [draw.textlength(ln, font=font) for ln in lines]
    last_cap = max(1.0, caps[n_lines - 1])
    last_fill = widths[-1] / last_cap
    if last_fill >= 0.38 and len(lines[-1]) > 2:
        return lines

    def _score(cand_lines: list[str]) -> float:
        cw = [draw.textlength(ln, font=font) for ln in cand_lines]
        fills = [cw[i] / max(1.0, caps[i]) for i in range(len(cand_lines))]
        mean_diff = float(np.std(fills))
        orphan_pen = 1.0 if (fills[-1] < 0.35 or len(cand_lines[-1]) <= 1) else (0.45 if len(cand_lines[-1]) <= 2 else 0.0)
        return mean_diff + 2.0 * orphan_pen

    best = lines
    best_score = _score(lines)
    scales = (0.94, 0.88, 0.82, 0.76) if not is_rect else (0.94, 0.88, 0.82)
    for sc in scales:
        tight_caps = [c * sc for c in caps]
        cand = _wrap_into_capacities(draw, tokens, font, tight_caps)
        if cand is not None and len(cand) == n_lines:
            cand_score = _score(cand)
            if cand_score + 0.05 < best_score:
                best = cand
                best_score = cand_score
    return best


def _lines_fit_inside_mask(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    positions: list[tuple[float, float]],
    font: ImageFont.FreeTypeFont,
    sz: int,
    mask: np.ndarray,
    stroke_w: int = 0,
) -> bool:
    """Verify every line's rendered bbox corners stay inside mask (for non-rect bubbles)."""
    mh, mw = mask.shape[:2]
    for ln, (cx_loc, y_loc) in zip(lines, positions):
        bb = draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)
        gw = bb[2] - bb[0]
        gh = bb[3] - bb[1]
        cy_line = y_loc + sz * 0.5
        lx0 = int(np.floor(cx_loc - gw * 0.5))
        lx1 = int(np.ceil(cx_loc + gw * 0.5)) - 1
        ly0 = int(np.floor(cy_line - gh * 0.5))
        ly1 = int(np.ceil(cy_line + gh * 0.5)) - 1
        if lx0 < 0 or ly0 < 0 or lx1 >= mw or ly1 >= mh:
            return False
        # Check all 4 corners and top/bottom midpoints
        mid_x = (lx0 + lx1) // 2
        pts = ((lx0, ly0), (lx1, ly0), (lx0, ly1), (lx1, ly1), (mid_x, ly0), (mid_x, ly1))
        for px, py in pts:
            if not mask[py, px]:
                return False
    return True


def _layout_contour(
    draw: ImageDraw.ImageDraw,
    text: str,
    mask: np.ndarray,
    font_path: str,
    size_hi: int,
    size_lo: int,
    lh_ratio: float,
    is_rect: bool,
    stroke_w: int = 0,
    balance_lines: bool = True,
) -> tuple[int, ImageFont.FreeTypeFont, list[str], list[tuple[float, float]], int, bool]:
    """Find optimal font size & line count inside contour mask; returns (..., overflowed)."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        font = load_font(font_path, size_lo)
        return size_lo, font, [text], [(mask.shape[1] * 0.5, mask.shape[0] * 0.5)], int(size_lo * lh_ratio), True

    pad_sw = max(0, int(stroke_w)) * 2
    my0, my1 = int(ys.min()), int(ys.max())
    mx0, mx1 = int(xs.min()), int(xs.max())
    avail_h = max(12, my1 - my0 + 1 - pad_sw)
    avail_w = max(20, mx1 - mx0 + 1 - pad_sw)
    cy_mask = float(np.median(ys))
    tokens = tokenize(text)
    bbox_retries_left = 4

    for sz in range(size_hi, size_lo - 1, -1):
        font = load_font(font_path, sz)
        lh = max(sz + 2, int(round(sz * lh_ratio)))
        max_lines = max(1, (avail_h - sz) // lh + 1)

        for n_lines in range(1, max_lines + 1):
            tot_h = lh * (n_lines - 1) + sz
            if tot_h > avail_h + 2:
                break
            start_y = cy_mask - tot_h / 2.0
            if start_y < my0:
                start_y = float(my0)
            if start_y + tot_h > my1 + 1:
                start_y = max(float(my0), float(my1 + 1 - tot_h))

            spans: list[tuple[float, float]] = []
            valid_bands = True
            for li in range(n_lines):
                ly0 = int(round(start_y + li * lh))
                ly1 = int(round(ly0 + sz))
                sp = _span_at_band(mask, ly0, ly1)
                if sp is None or (sp[1] - sp[0] - pad_sw) < sz * 1.1:
                    valid_bands = False
                    break
                spans.append(sp)

            if not valid_bands:
                continue

            caps = [max(10.0, sp[1] - sp[0] - pad_sw) for sp in spans]
            wrapped = _wrap_into_capacities(draw, tokens, font, caps)
            if wrapped is not None and len(wrapped) == n_lines:
                if balance_lines:
                    wrapped = _balance_wrapped_lines(draw, tokens, font, caps, wrapped, is_rect=is_rect)
                elif n_lines >= 2 and len(wrapped[-1]) <= 1 and not is_rect:
                    tight_caps = [c * 0.84 for c in caps]
                    wrapped_t = _wrap_into_capacities(draw, tokens, font, tight_caps)
                    if wrapped_t is not None and len(wrapped_t) == n_lines and len(wrapped_t[-1]) >= 2:
                        wrapped = wrapped_t

                positions = [((spans[li][0] + spans[li][1]) * 0.5, start_y + li * lh) for li in range(n_lines)]
                return sz, font, wrapped, positions, lh, False

    # Fallback at size_lo
    font = load_font(font_path, size_lo)
    lh = max(size_lo + 2, int(round(size_lo * lh_ratio)))
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if draw.textlength(cur + tok, font=font) <= avail_w or not cur:
            cur += tok
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    tot_h = lh * (len(lines) - 1) + size_lo
    start_y = max(0.0, cy_mask - tot_h / 2.0)
    cx_box = (mx0 + mx1) * 0.5
    positions = [(cx_box, start_y + i * lh) for i in range(len(lines))]
    max_w_line = max((draw.textlength(ln, font=font) for ln in lines), default=0.0)
    overflowed = (tot_h > avail_h + 2) or (max_w_line > avail_w + 2)
    return size_lo, font, lines, positions, lh, bool(overflowed)


def _is_plate_block(blk: dict[str, Any], meta: dict[str, Any], cfg: TypesetterConfig) -> bool:
    opt = {**(blk.get("opt") or {}), **(meta.get("opt") or {})}
    if opt.get("no_plate"):
        return False
    kind = meta.get("kind", blk.get("kind", "text_free"))
    return bool(
        opt.get("plate")
        or meta.get("plate")
        or (kind == "text_free" and cfg.plate_mode and not meta.get("is_flat", False))
    )


def typeset_page(
    arr_rgb: np.ndarray,
    blocks_with_meta: list[tuple[dict[str, Any], dict[str, Any]]],
    cfg: TypesetterConfig,
    font_bold_path: str,
    styles: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render all translated blocks onto cleaned page image and return QA warnings."""
    H, W = arr_rgb.shape[:2]
    img = Image.fromarray(arr_rgb)
    draw = ImageDraw.Draw(img)
    qa_warnings: list[dict[str, Any]] = []

    base_hi = max(24, min(60, int(round(H * float(cfg.font_size_hi_ratio)))))
    eff_lh_ratio = float(cfg.line_height_ratio)
    use_style = bool(getattr(cfg, "style_fidelity", True)) and styles is not None
    use_align = bool(getattr(cfg, "use_source_alignment", True))
    use_rot = bool(getattr(cfg, "enable_rotated_text", True))
    rot_max = float(getattr(cfg, "rotation_max_deg", 25.0))
    use_shadow = bool(getattr(cfg, "enable_text_shadow", True))
    use_balance = bool(getattr(cfg, "balance_lines", True))

    # Pass 1: draw all fallback/forced plates first so a plate never covers a neighbour's text
    for blk, meta in blocks_with_meta:
        if not blk.get("zh", "").strip():
            continue
        if _is_plate_block(blk, meta, cfg):
            opt = {**(blk.get("opt") or {}), **(meta.get("opt") or {})}
            tx0, ty0, tx1, ty1 = blk["text_box"]
            pbg = tuple(int(v) for v in opt.get("plate_bg", (18, 20, 26)))
            draw.rounded_rectangle(
                [max(0, tx0 - 12), max(0, ty0 - 10), min(W, tx1 + 12), min(H, ty1 + 10)],
                radius=10,
                fill=pbg,
            )

    # Pass 2: layout and draw all Chinese text on top
    for blk, meta in blocks_with_meta:
        zh = blk.get("zh", "").strip().replace("--", "——").replace("...", "……")
        if not zh:
            continue
        kind = meta.get("kind", blk.get("kind", "text_free"))
        opt = {**(blk.get("opt") or {}), **(meta.get("opt") or {})}
        tx0, ty0, tx1, ty1 = blk["text_box"]
        th = max(12, ty1 - ty0)

        if kind == "recap":
            if th < 75:
                size_hi = max(18, min(base_hi, int(round(th * 0.78))))
            else:
                size_hi = base_hi
        elif kind == "text_free" and len(zh) <= 14:
            size_hi = max(base_hi, min(72, int(round(th * 0.85))))
        elif kind == "fill":
            size_hi = max(base_hi, min(64, int(round(th * 0.95))))
        else:
            size_hi = base_hi

        is_plate = _is_plate_block(blk, meta, cfg)
        if is_plate:
            px, py = 12, 10
            bx0, by0 = max(0, tx0 - px), max(0, ty0 - py)
            bx1, by1 = min(W, tx1 + px), min(H, ty1 + py)
            cw, ch = max(1, bx1 - bx0), max(1, by1 - by0)
            inset_x = min(8, max(0, (cw - 12) // 2))
            inset_y = min(8, max(0, (ch - 12) // 2))
            mask = np.zeros((ch, cw), dtype=bool)
            mask[inset_y : ch - inset_y, inset_x : cw - inset_x] = True
            is_rect = True
            lum = 20.0
            size_hi = max(size_hi, min(72, int(round(max(12, ch - 2 * inset_y) * 0.8))))
        else:
            mask, (bx0, by0, bx1, by1), is_rect = _build_usable_mask(
                arr_rgb, blk, meta, cfg.contour_margin_ratio, getattr(cfg, "margin_preset", "standard")
            )
            lum = float(meta.get("lum", 255.0))

        if opt.get("size_max"):
            size_hi = min(size_hi, int(opt["size_max"]))
        if opt.get("size_scale"):
            size_hi = max(cfg.font_size_lo, int(round(size_hi * float(opt["size_scale"]))))
        size_hi = max(cfg.font_size_lo, size_hi)

        st = styles.get(blk.get("id", "")) if use_style and styles else None
        font_class = getattr(st, "font_class", "dialogue") if st is not None else "dialogue"
        eff_font_path = resolve_font_path(cfg, font_bold_path, font_class)

        # Resolve color/stroke/shadow first so layout capacity can account for stroke width
        if opt.get("fg"):
            fg = tuple(int(v) for v in opt["fg"])
            stroke_col = None
            sw = 0
        elif is_plate:
            fg = (250, 250, 250)
            stroke_col = None
            sw = 0
        elif kind == "recap":
            if st is not None and st.fg is not None and st.fg_conf >= 0.50:
                fg = st.fg
            elif lum > 150:
                fg = (17, 17, 17)
            else:
                fg = (255, 226, 90) if meta.get("is_warning") else (248, 248, 248)
            stroke_col = None
            sw = 0
        elif kind == "text_free" and not meta.get("is_flat", False):
            if st is not None and st.fg is not None and st.fg_conf >= 0.50:
                fg = st.fg
            else:
                ink_fg = meta.get("ink_fg")
                fg = tuple(int(v) for v in ink_fg) if ink_fg else ((250, 250, 250) if lum < 175 else (17, 17, 17))
            if st is not None and st.stroke is not None and st.stroke_width >= 0.8:
                stroke_col = st.stroke
                sw = max(1, min(4, int(round(st.stroke_width))))
            else:
                fg_lum = 0.299 * fg[0] + 0.587 * fg[1] + 0.114 * fg[2]
                stroke_col = (15, 15, 15) if fg_lum >= 128 else (248, 248, 248)
                sw = cfg.text_free_stroke_width
        else:
            if st is not None and st.fg is not None and st.fg_conf >= 0.50:
                fg = st.fg
            else:
                ink_fg = meta.get("ink_fg")
                fg = tuple(int(v) for v in ink_fg) if ink_fg else ((17, 17, 17) if lum > 110 else (250, 250, 250))
            stroke_col = None
            sw = 0

        if "stroke" in opt:
            if opt["stroke"] is False:
                sw = 0
                stroke_col = None
            elif opt["stroke"] is True and sw == 0:
                fg_lum = 0.299 * fg[0] + 0.587 * fg[1] + 0.114 * fg[2]
                stroke_col = (15, 15, 15) if fg_lum >= 128 else (248, 248, 248)
                sw = cfg.text_free_stroke_width

        sz, font, lines, positions, lh, overflowed = _layout_contour(
            draw=draw,
            text=zh,
            mask=mask,
            font_path=eff_font_path,
            size_hi=size_hi,
            size_lo=cfg.font_size_lo,
            lh_ratio=eff_lh_ratio,
            is_rect=is_rect,
            stroke_w=sw,
            balance_lines=use_balance,
        )
        if overflowed and cfg.font_size_lo > 12:
            retry_lo = max(12, cfg.font_size_lo - 2)
            sz2, font2, lines2, pos2, lh2, ov2 = _layout_contour(
                draw=draw,
                text=zh,
                mask=mask,
                font_path=eff_font_path,
                size_hi=min(size_hi, cfg.font_size_lo),
                size_lo=retry_lo,
                lh_ratio=eff_lh_ratio,
                is_rect=is_rect,
                stroke_w=sw,
                balance_lines=use_balance,
            )
            if not ov2 or sz2 < sz:
                sz, font, lines, positions, lh, overflowed = sz2, font2, lines2, pos2, lh2, ov2

        # Determine alignment: speech bubbles stay centered; recap captions respect estimated alignment
        align = "center"
        if use_align and st is not None and kind == "recap" and is_rect:
            align = st.align

        # Optional rotated rendering for single-line text_free titles/SFX
        angle_deg = float(getattr(st, "angle_deg", 0.0)) if (st is not None and use_rot) else 0.0
        draw_shadow = bool(use_shadow and st is not None and st.has_shadow and kind == "text_free" and not meta.get("is_flat", False))
        rendered_rotated = False
        if (
            kind == "text_free"
            and len(lines) == 1
            and 5.0 <= abs(angle_deg) <= rot_max
        ):
            ln = lines[0]
            bb = draw.textbbox((0, 0), ln, font=font, stroke_width=sw)
            gw, gh = bb[2] - bb[0], bb[3] - bb[1]
            pad_r = max(8, sw + 6)
            layer = Image.new("RGBA", (max(1, gw + 2 * pad_r), max(1, gh + 2 * pad_r)), (0, 0, 0, 0))
            ldraw = ImageDraw.Draw(layer)
            tx_l = pad_r - bb[0]
            ty_l = pad_r - bb[1]
            if draw_shadow:
                ldraw.text((tx_l + 2, ty_l + 2), ln, fill=(10, 10, 10, 150), font=font)
            if sw > 0 and stroke_col is not None:
                ldraw.text((tx_l, ty_l), ln, fill=(*fg, 255), font=font, stroke_width=sw, stroke_fill=(*stroke_col, 255))
            else:
                ldraw.text((tx_l, ty_l), ln, fill=(*fg, 255), font=font)
            rot_layer = layer.rotate(-angle_deg, expand=True, resample=Image.Resampling.BICUBIC)
            cx_page = (bx0 + bx1) * 0.5
            cy_page = (by0 + by1) * 0.5
            px_r = int(round(cx_page - rot_layer.width * 0.5))
            py_r = int(round(cy_page - rot_layer.height * 0.5))
            if px_r >= 0 and py_r >= 0 and px_r + rot_layer.width <= W and py_r + rot_layer.height <= H:
                img.paste(rot_layer, (px_r, py_r), rot_layer)
                rendered_rotated = True

        if not rendered_rotated:
            m_ys, m_xs = np.where(mask)
            left_edge = float(m_xs.min()) if len(m_xs) > 0 else 0.0
            right_edge = float(m_xs.max()) if len(m_xs) > 0 else float(mask.shape[1])
            for ln, (cx_loc, y_loc) in zip(lines, positions):
                bb = draw.textbbox((0, 0), ln, font=font, stroke_width=sw)
                gw = bb[2] - bb[0]
                gh = bb[3] - bb[1]
                cy_line = y_loc + sz * 0.5
                if align == "left":
                    px = bx0 + left_edge - bb[0]
                elif align == "right":
                    px = bx0 + right_edge - gw - bb[0]
                else:
                    px = bx0 + cx_loc - gw * 0.5 - bb[0]
                py = by0 + cy_line - gh * 0.5 - bb[1]
                if draw_shadow:
                    sh_layer = Image.new("RGBA", (max(1, gw + 10), max(1, gh + 10)), (0, 0, 0, 0))
                    ImageDraw.Draw(sh_layer).text((2 - bb[0], 2 - bb[1]), ln, fill=(10, 10, 10, 150), font=font)
                    img.paste(sh_layer, (int(round(px + bb[0])), int(round(py + bb[1]))), sh_layer)
                if sw > 0 and stroke_col is not None:
                    draw.text((px, py), ln, fill=fg, font=font, stroke_width=sw, stroke_fill=stroke_col)
                else:
                    draw.text((px, py), ln, fill=fg, font=font)

        en_txt = blk.get("en", "").strip()
        if sz < cfg.qa_min_font_size:
            qa_warnings.append(
                {
                    "id": blk["id"],
                    "text_box": blk["text_box"],
                    "reason": f"small_font_{sz}px",
                    "en": blk.get("en", ""),
                    "zh": zh,
                }
            )
        if overflowed:
            qa_warnings.append(
                {
                    "id": blk["id"],
                    "text_box": blk["text_box"],
                    "reason": "text_overflow",
                    "en": blk.get("en", ""),
                    "zh": zh,
                }
            )
        if zh == en_txt and sum(c.isascii() and c.isalpha() for c in en_txt) >= 3:
            qa_warnings.append(
                {
                    "id": blk["id"],
                    "text_box": blk["text_box"],
                    "reason": "untranslated",
                    "en": blk.get("en", ""),
                    "zh": zh,
                }
            )

    return np.array(img), qa_warnings


def draw_cover_credit(
    arr_rgb: np.ndarray,
    text: str,
    font_path: str,
    corner: str = "bottom_right",
) -> np.ndarray:
    """Draw a clean semi-transparent corner credit badge on the cover/first page."""
    txt = text.strip()
    if not txt:
        return arr_rgb
    H, W = arr_rgb.shape[:2]
    base = Image.fromarray(arr_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    sz = max(18, min(44, int(round(H * 0.0115))))
    font = ImageFont.truetype(font_path, sz)
    l, t, r, b = draw.textbbox((0, 0), txt, font=font)
    tw, th = r - l, b - t
    pad_x = max(12, int(round(sz * 0.60)))
    pad_y = max(7, int(round(sz * 0.34)))
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y
    margin = max(16, int(round(min(W, H) * 0.018)))

    if corner == "bottom_left":
        x0, y0 = margin, H - margin - bh
    elif corner == "top_right":
        x0, y0 = W - margin - bw, margin
    elif corner == "top_left":
        x0, y0 = margin, margin
    else:  # bottom_right
        x0, y0 = W - margin - bw, H - margin - bh

    x0 = max(0, min(W - bw, x0))
    y0 = max(0, min(H - bh, y0))

    draw.rounded_rectangle(
        [x0, y0, x0 + bw, y0 + bh],
        radius=max(8, bh // 4),
        fill=(14, 16, 22, 178),
        outline=(255, 255, 255, 95),
        width=max(1, sz // 24),
    )
    tx = x0 + (bw - tw) * 0.5 - l
    ty = y0 + (bh - th) * 0.5 - t
    draw.text((tx, ty), txt, font=font, fill=(252, 252, 252, 245))
    return np.array(Image.alpha_composite(base, overlay).convert("RGB"))
