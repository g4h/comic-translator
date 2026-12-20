from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import torch

from comic_tl.config import InpainterConfig
from comic_tl.mask_refine import refine_erase_mask

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def ensure_lama_weights(path: str | Path) -> Path:
    p = Path(path)
    if p.exists() and p.stat().st_size > 100_000_000:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(LAMA_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = p.with_suffix(".pt.tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(p)
    return p


class ComicInpainter:
    def __init__(self, cfg: InpainterConfig, device: str = "cuda", load_lama: bool = True) -> None:
        self.cfg = cfg
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.lama = None
        if load_lama and cfg.use_lama_for_complex:
            weights = ensure_lama_weights(cfg.lama_model_path)
            self.lama = torch.jit.load(str(weights), map_location=self.device).eval()

    @staticmethod
    def estimate_bg_and_flatness(
        crop: np.ndarray,
        ctd_crop: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        ch, cw = crop.shape[:2]
        iy0, iy1 = int(ch * 0.14), int(ch * 0.86)
        ix0, ix1 = int(cw * 0.10), int(cw * 0.90)
        inner = crop[iy0:iy1, ix0:ix1] if (iy1 - iy0) > 6 and (ix1 - ix0) > 6 else crop
        inner_flat = inner.reshape(-1, 3).astype(np.float32)

        bg = None
        std = 999.0
        if ctd_crop is not None:
            ctd_in = ctd_crop[iy0:iy1, ix0:ix1] if (iy1 - iy0) > 6 and (ix1 - ix0) > 6 else ctd_crop
            non_text = inner[ctd_in < 80]
            if len(non_text) >= 40:
                flat = non_text.astype(np.float32)
                q = (non_text >> 3).astype(np.int32)
                keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
                vals, counts = np.unique(keys, return_counts=True)
                top = vals[np.argmax(counts)]
                bg = np.median(flat[keys == top], axis=0)
                d = np.sqrt(((flat - bg.astype(np.float32)) ** 2).sum(axis=1))
                near = flat[d < 45.0]
                std = float(np.mean(np.std(near, axis=0))) if len(near) > 10 else float(np.mean(np.std(flat, axis=0)))

        if bg is None:
            q = (inner.reshape(-1, 3) >> 3).astype(np.int32)
            keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
            vals, counts = np.unique(keys, return_counts=True)
            top = vals[np.argmax(counts)]
            bg = np.median(inner_flat[keys == top], axis=0)
            d = np.sqrt(((inner_flat - bg.astype(np.float32)) ** 2).sum(axis=1))
            near_bg = inner_flat[d < 45.0]
            std = float(np.mean(np.std(near_bg, axis=0))) if len(near_bg) > 10 else 999.0

        bg_u8 = np.round(bg).astype(np.uint8)
        d_inner = np.sqrt(((inner_flat - bg.astype(np.float32)) ** 2).sum(axis=1))
        flatness = float((d_inner < 45.0).mean())
        return bg_u8, std, flatness

    @staticmethod
    def _chromatic_ink(pixels: np.ndarray | None, bg: np.ndarray) -> list[int] | None:
        """Return dominant saturated ink colour (e.g. yellow title) if distinct from bg, else None."""
        if pixels is None or len(pixels) < 15:
            return None
        med = np.median(pixels.reshape(-1, 3).astype(np.float32), axis=0)
        mx = float(med.max())
        mn = float(med.min())
        sat = (mx - mn) / max(1.0, mx)
        lum_ink = 0.299 * float(med[0]) + 0.587 * float(med[1]) + 0.114 * float(med[2])
        lum_bg = 0.299 * float(bg[0]) + 0.587 * float(bg[1]) + 0.114 * float(bg[2])
        if sat > 0.35 and abs(lum_ink - lum_bg) >= 55.0:
            return [int(round(med[0])), int(round(med[1])), int(round(med[2]))]
        return None

    @staticmethod
    def _extract_ink_mask(crop: np.ndarray, bg: np.ndarray, thr: float) -> np.ndarray:
        ch, cw = crop.shape[:2]
        dist = np.sqrt(((crop.astype(np.float32) - bg.astype(np.float32)) ** 2).sum(axis=2))
        mask = dist > thr
        if not mask.any():
            return mask
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        keep = np.zeros(n, bool)
        crop_area = float(ch * cw)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            x, y, w, h = (
                stats[i, cv2.CC_STAT_LEFT],
                stats[i, cv2.CC_STAT_TOP],
                stats[i, cv2.CC_STAT_WIDTH],
                stats[i, cv2.CC_STAT_HEIGHT],
            )
            touches = x <= 1 or y <= 1 or x + w >= cw - 1 or y + h >= ch - 1
            if area < 4:
                continue
            if area > 0.045 * crop_area:
                continue
            if touches:
                continue
            if w > 0.85 * cw or h > 0.58 * ch:
                continue
            keep[i] = True
        return keep[lab]

    @staticmethod
    def _find_bubble_interior(
        arr_rgb: np.ndarray,
        text_box: list[int],
        bg: np.ndarray,
        ctd_mask: np.ndarray | None,
        other_text_boxes: list[list[int]] | None = None,
    ) -> tuple[bool, tuple[int, int, int, int] | None, np.ndarray | None, np.ndarray | None]:
        """Bounded flood-fill around text_box to locate speech bubble / caption box interior."""
        H, W = arr_rgb.shape[:2]
        tx0, ty0, tx1, ty1 = text_box
        tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)
        sx0 = max(0, tx0 - min(180, tw))
        sy0 = max(0, ty0 - min(180, th))
        sx1 = min(W, tx1 + min(180, tw))
        sy1 = min(H, ty1 + min(180, th))

        search = arr_rgb[sy0:sy1, sx0:sx1].astype(np.float32)
        dist = np.sqrt(((search - bg.astype(np.float32)) ** 2).sum(axis=2))
        flat_u8 = (dist <= 40.0).astype(np.uint8)
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(flat_u8, connectivity=8)

        rx0, ry0 = tx0 - sx0, ty0 - sy0
        rx1, ry1 = tx1 - sx0, ty1 - sy0
        sub_lab = labels[ry0:ry1, rx0:rx1]
        if ctd_mask is not None:
            sub_ctd = ctd_mask[ty0:ty1, tx0:tx1]
            valid = sub_lab[(sub_lab > 0) & (sub_ctd < 80)]
        else:
            valid = sub_lab[sub_lab > 0]
        if len(valid) == 0:
            valid = sub_lab[sub_lab > 0]
        if len(valid) == 0:
            return False, None, None, None

        vals, cnts = np.unique(valid, return_counts=True)
        best_lbl = int(vals[np.argmax(cnts)])
        area = int(stats[best_lbl, cv2.CC_STAT_AREA])
        t_area = tw * th
        page_area = H * W

        # Check boundedness: shouldn't leak across huge background (>25% of page) and should cover >=35% of text_box
        if area < 0.35 * t_area or area > 0.25 * page_area:
            return False, None, None, None

        bx = int(stats[best_lbl, cv2.CC_STAT_LEFT])
        by = int(stats[best_lbl, cv2.CC_STAT_TOP])
        bw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])

        touches_edges = (
            (bx <= 1 and sx0 > 0)
            + (by <= 1 and sy0 > 0)
            + (bx + bw >= (sx1 - sx0) - 1 and sx1 < W)
            + (by + bh >= (sy1 - sy0) - 1 and sy1 < H)
        )
        if touches_edges >= 3 and area > 2.8 * t_area:
            return False, None, None, None

        comp_mask = (labels[by : by + bh, bx : bx + bw] == best_lbl).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(comp_mask)
        if contours:
            cv2.drawContours(filled_mask, contours, -1, 1, thickness=cv2.FILLED)
        else:
            filled_mask = comp_mask

        gx0, gy0 = sx0 + bx, sy0 + by
        gx1, gy1 = gx0 + bw, gy0 + bh

        # Strict enclosure check: a true bubble must enclose text_box (prevent gradient patches)
        if (
            gx0 > tx0 + 0.12 * tw
            or gx1 < tx1 - 0.12 * tw
            or gy0 > ty0 + 0.12 * th
            or gy1 < ty1 - 0.12 * th
        ):
            return False, None, None, None

        full_mask = filled_mask.astype(bool)
        typeset_mask = full_mask.copy()

        # Only split for typesetting when a neighboring text block's center actually
        # lies INSIDE full_mask (i.e. a genuine joined/figure-8 double speech bubble).
        if other_text_boxes:
            tcx = (tx0 + tx1) * 0.5
            tcy = (ty0 + ty1) * 0.5
            for ob in other_text_boxes:
                if ob == text_box:
                    continue
                ox0, oy0, ox1, oy1 = ob
                if ox1 <= gx0 or ox0 >= gx1 or oy1 <= gy0 or oy0 >= gy1:
                    continue
                ocx = (ox0 + ox1) * 0.5
                ocy = (oy0 + oy1) * 0.5
                # Check if neighbor actually sits inside the same flood-filled bubble
                rx_a, ry_a = max(0, ox0 - gx0), max(0, oy0 - gy0)
                rx_b, ry_b = min(bw, ox1 - gx0), min(bh, oy1 - gy0)
                if rx_b <= rx_a or ry_b <= ry_a:
                    continue
                if full_mask[ry_a:ry_b, rx_a:rx_b].mean() < 0.25:
                    continue
                dx = abs(ocx - tcx)
                dy = abs(ocy - tcy)
                if dx < 2 and dy < 2:
                    continue
                if dy >= dx:
                    mid_y = (ty1 + oy0) * 0.5 if ty1 <= oy0 else ((ty0 + oy1) * 0.5 if oy1 <= ty0 else (tcy + ocy) * 0.5)
                    loc_mid = int(round(mid_y - gy0))
                    if tcy < ocy:
                        typeset_mask[max(0, loc_mid) :, :] = False
                    else:
                        typeset_mask[: min(bh, loc_mid), :] = False
                else:
                    mid_x = (tx1 + ox0) * 0.5 if tx1 <= ox0 else ((tx0 + ox1) * 0.5 if ox1 <= tx0 else (tcx + ocx) * 0.5)
                    loc_mid = int(round(mid_x - gx0))
                    if tcx < ocx:
                        typeset_mask[:, max(0, loc_mid) :] = False
                    else:
                        typeset_mask[:, : min(bw, loc_mid)] = False

        if not typeset_mask.any():
            return False, None, None, None
        return True, (gx0, gy0, gx1, gy1), full_mask, typeset_mask

    @torch.no_grad()
    def _run_lama(self, crop_rgb: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
        assert self.lama is not None
        h, w = crop_rgb.shape[:2]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        img_p = cv2.copyMakeBorder(crop_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        msk_u8 = mask_bool.astype(np.uint8) * 255
        msk_p = cv2.copyMakeBorder(msk_u8, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

        t_img = torch.from_numpy(img_p).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        t_msk = (torch.from_numpy(msk_p).unsqueeze(0).unsqueeze(0).float().to(self.device) > 127.0).float()

        out = self.lama(t_img, t_msk)
        out_np = (out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        return out_np[:h, :w]

    @staticmethod
    def _dominant_color(pixels: np.ndarray) -> np.ndarray | None:
        """Most frequent (5-bit quantised) colour of an (N,3) pixel array, refined by median."""
        if pixels is None or len(pixels) < 10:
            return None
        px = pixels.reshape(-1, 3)
        q = (px >> 3).astype(np.int32)
        keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
        vals, cnt = np.unique(keys, return_counts=True)
        return np.median(px[keys == vals[np.argmax(cnt)]].astype(np.float32), axis=0)

    @classmethod
    def _clean_recap_band(cls, arr_rgb: np.ndarray, box: list[int], is_warning: bool) -> np.ndarray:
        """Erase recap/credits English text and return the background colour actually used.

        Colours are sampled from the page (no per-series hardcoding): warning banners are
        filled with their dominant non-text colour, body text bands with a vertical gradient
        between the clean strips just above and below the band.
        """
        H, W = arr_rgb.shape[:2]
        tx0, ty0, tx1, ty1 = box
        x0, x1 = max(0, tx0 - 8), min(W, tx1 + 8)
        y0, y1 = max(0, ty0 - 4), min(H, ty1 + 4)
        if y1 <= y0 or x1 <= x0:
            return np.array([24, 52, 104], dtype=np.float32)

        band = arr_rgb[y0:y1, x0:x1].reshape(-1, 3)
        band_f = band.astype(np.float32)
        band_lum = 0.299 * band_f[:, 0] + 0.587 * band_f[:, 1] + 0.114 * band_f[:, 2]

        if is_warning:
            # Banner colour = dominant colour among non-bright pixels (lettering is white/yellow)
            col = cls._dominant_color(band[band_lum < 190])
            if col is None:
                col = cls._dominant_color(band)
            col = np.array([170, 28, 34], dtype=np.float32) if col is None else col
            arr_rgb[y0:y1, x0:x1] = np.round(col).astype(np.uint8)
            return col

        def _strip_bg(sy_a: int, sy_b: int) -> np.ndarray | None:
            sa, sb = max(0, sy_a), min(H, sy_b)
            if sb <= sa:
                return None
            strip = arr_rgb[sa:sb, x0:x1].reshape(-1, 3).astype(np.float32)
            # Exclude bright white/red text or rule pixels when estimating blue/dark backdrop
            lum = 0.299 * strip[:, 0] + 0.587 * strip[:, 1] + 0.114 * strip[:, 2]
            is_red = (strip[:, 0] > 130) & (strip[:, 1] < 70) & (strip[:, 2] < 70)
            clean = strip[(lum < 175) & (~is_red)]
            if len(clean) >= 20:
                return np.median(clean, axis=0)
            return np.median(strip, axis=0)

        top_col = _strip_bg(y0 - 8, y0 - 1)
        bot_col = _strip_bg(y1 + 1, y1 + 8)
        if top_col is None and bot_col is None:
            own = cls._dominant_color(band[band_lum < 175])
            top_col = bot_col = own if own is not None else np.array([24, 52, 104], dtype=np.float32)
        elif top_col is None:
            top_col = bot_col
        elif bot_col is None:
            bot_col = top_col

        bh = y1 - y0
        t = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None, None]
        grad = (1.0 - t) * top_col[None, None, :] + t * bot_col[None, None, :]
        arr_rgb[y0:y1, x0:x1] = np.clip(grad, 0, 255).round().astype(np.uint8)
        return (np.asarray(top_col, np.float32) + np.asarray(bot_col, np.float32)) * 0.5

    @staticmethod
    def _find_gradient_caption_box(
        arr_rgb: np.ndarray,
        text_box: list[int],
        ctd_mask: np.ndarray | None,
    ) -> tuple[bool, tuple[int, int, int, int] | None, np.ndarray | None]:
        """Detect rectangular gradient-filled narration/caption boxes enclosed by a crisp border.

        Uses Sobel edge gating (instead of single-color distance) so smooth gradients
        like white->green or cyan->blue are recovered cleanly at their true box borders.
        """
        if ctd_mask is None:
            return False, None, None
        H, W = arr_rgb.shape[:2]
        tx0, ty0, tx1, ty1 = [int(v) for v in text_box]
        tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)
        t_area = tw * th
        page_area = H * W

        pad = min(140, max(60, max(tw, th)))
        sx0, sy0 = max(0, tx0 - pad), max(0, ty0 - pad)
        sx1, sy1 = min(W, tx1 + pad), min(H, ty1 + pad)
        roi = arr_rgb[sy0:sy1, sx0:sx1]
        roi_ctd = ctd_mask[sy0:sy1, sx0:sx1]
        if roi.shape[0] < 16 or roi.shape[1] < 16:
            return False, None, None

        roi_f = roi.astype(np.float32)
        gx = cv2.Sobel(roi_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_f, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt((gx ** 2 + gy ** 2).sum(axis=2))
        text_m = cv2.dilate((roi_ctd > 55).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        smooth = (gmag < 45.0) | text_m

        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(smooth.astype(np.uint8), connectivity=4)
        rx0, ry0 = tx0 - sx0, ty0 - sy0
        rx1, ry1 = tx1 - sx0, ty1 - sy0
        sub_lab = labels[ry0:ry1, rx0:rx1]
        sub_ctd = roi_ctd[ry0:ry1, rx0:rx1]
        valid = sub_lab[(sub_lab > 0) & (sub_ctd < 55)]
        if len(valid) == 0:
            return False, None, None

        vals, cnts = np.unique(valid, return_counts=True)
        best_lbl = int(vals[np.argmax(cnts)])
        bx = int(stats[best_lbl, cv2.CC_STAT_LEFT])
        by = int(stats[best_lbl, cv2.CC_STAT_TOP])
        bw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[best_lbl, cv2.CC_STAT_AREA])

        rect_ratio = area / float(max(1, bw * bh))
        if rect_ratio < 0.90:
            return False, None, None
        if area < 0.85 * t_area or area > 0.12 * page_area or area > 3.2 * t_area:
            return False, None, None
        if (
            (bx <= 1 and sx0 > 0)
            or (by <= 1 and sy0 > 0)
            or (bx + bw >= roi.shape[1] - 1 and sx1 < W)
            or (by + bh >= roi.shape[0] - 1 and sy1 < H)
        ):
            return False, None, None

        gx0, gy0 = sx0 + bx, sy0 + by
        gx1, gy1 = gx0 + bw, gy0 + bh
        if (
            gx0 > tx0 + 0.12 * tw
            or gx1 < tx1 - 0.12 * tw
            or gy0 > ty0 + 0.12 * th
            or gy1 < ty1 - 0.12 * th
        ):
            return False, None, None

        comp_mask = (labels[by : by + bh, bx : bx + bw] == best_lbl)
        non_text_grad = gmag[by : by + bh, bx : bx + bw][comp_mask & (~text_m[by : by + bh, bx : bx + bw])]
        if len(non_text_grad) < 40 or float(np.median(non_text_grad)) >= 18.0:
            return False, None, None

        # Fill interior holes left by letter strokes / Sobel edges so erosion never shreds the caption box!
        comp_u8 = comp_mask.astype(np.uint8)
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(comp_u8)
        if contours:
            cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        else:
            filled = comp_u8

        return True, (gx0, gy0, gx1, gy1), filled.astype(bool)

    def inpaint_block(
        self,
        arr_rgb: np.ndarray,
        blk: dict[str, Any],
        page_ctd_mask: np.ndarray | None = None,
        other_text_boxes: list[list[int]] | None = None,
        abort_if_gpu_needed: bool = False,
    ) -> dict[str, Any]:
        """Erase original text in-place on arr_rgb and return rendering/contour metadata."""
        H, W = arr_rgb.shape[:2]
        tx0, ty0, tx1, ty1 = blk["text_box"]
        opt = dict(blk.get("opt") or {})

        if blk.get("kind") == "recap":
            en_txt = blk.get("en", "").upper()
            zh_txt = blk.get("zh", "")
            is_warning = "WARNING" in en_txt or "警告" in zh_txt
            col = self._clean_recap_band(arr_rgb, [tx0, ty0, tx1, ty1], is_warning=is_warning)
            return {
                "kind": "recap",
                "bg": [int(round(v)) for v in col],
                "is_flat": True,
                "is_warning": is_warning,
                "lum": float(0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]),
                "opt": opt,
            }

        # Override: solid fill panel behind text
        fill_col = opt.get("fill")
        if isinstance(fill_col, (list, tuple)) and len(fill_col) == 3:
            col_list = [int(v) for v in fill_col]
            fx0, fy0 = max(0, int(tx0)), max(0, int(ty0))
            fx1, fy1 = min(W, int(tx1)), min(H, int(ty1))
            if fx1 > fx0 and fy1 > fy0:
                arr_rgb[fy0:fy1, fx0:fx1] = np.array(col_list, dtype=np.uint8)
            lum = float(0.299 * col_list[0] + 0.587 * col_list[1] + 0.114 * col_list[2])
            return {
                "kind": "fill",
                "bg": col_list,
                "is_flat": True,
                "lum": lum,
                "opt": opt,
            }

        # Override: forced dark plate (leave underlying artwork untouched outside the plate)
        if opt.get("plate") and not opt.get("no_plate"):
            pbg = [int(v) for v in opt.get("plate_bg", [18, 20, 26])]
            return {
                "kind": "text_free",
                "bg": pbg,
                "is_flat": False,
                "lum": 20.0,
                "plate": True,
                "opt": opt,
            }

        ex, ey = 16, 14
        px0, py0 = max(0, tx0 - ex), max(0, ty0 - ey)
        px1, py1 = min(W, tx1 + ex), min(H, ty1 + ey)

        crop = arr_rgb[py0:py1, px0:px1].copy()
        ctd_crop = page_ctd_mask[py0:py1, px0:px1] if page_ctd_mask is not None else None
        ch, cw = crop.shape[:2]
        if ch < 8 or cw < 8:
            return {"kind": "text_free", "bg": [255, 255, 255], "is_flat": True, "lum": 255.0, "opt": opt}

        bg, bg_std, flatness = self.estimate_bg_and_flatness(crop, ctd_crop)
        is_flat = (bg_std <= self.cfg.flat_std_threshold) and (flatness >= self.cfg.flat_ratio_threshold)

        found_bubble = False
        interior_bbox = None
        full_mask = None
        typeset_mask = None
        if is_flat:
            found_bubble, interior_bbox, full_mask, typeset_mask = self._find_bubble_interior(
                arr_rgb, [tx0, ty0, tx1, ty1], bg, page_ctd_mask, other_text_boxes=other_text_boxes
            )

        found_grad_box = False
        if not is_flat and page_ctd_mask is not None:
            found_grad_box, interior_bbox, full_mask = self._find_gradient_caption_box(
                arr_rgb, [tx0, ty0, tx1, ty1], page_ctd_mask
            )
            if found_grad_box and interior_bbox is not None and full_mask is not None:
                typeset_mask = full_mask.copy()

        if (is_flat and found_bubble or found_grad_box) and interior_bbox is not None and full_mask is not None and typeset_mask is not None:
            # Track 1: Erase across the FULL bubble/caption interior (gx0..gx1, gy0..gy1)
            # eroded by 2px (5x5) to protect black bubble outlines / caption borders.
            gx0, gy0, gx1, gy1 = interior_bbox
            b_crop = arr_rgb[gy0:gy1, gx0:gx1].copy()
            k_safe = np.ones((5, 5), np.uint8)
            safe_erase = cv2.erode(full_mask.astype(np.uint8), k_safe, iterations=1).astype(bool)

            if found_grad_box and page_ctd_mask is not None:
                # For gradient caption boxes, erase strictly by dilated CTD text mask (preserves smooth gradient!)
                ctd_b = page_ctd_mask[gy0:gy1, gx0:gx1]
                ink = (ctd_b > 55) & safe_erase
                ink_fg = self._chromatic_ink(b_crop[ink], bg) if ink.sum() >= 20 else None
                if ink.sum() >= 8:
                    k7 = np.ones((7, 7), np.uint8)
                    er = cv2.dilate(ink.astype(np.uint8), k7, iterations=1).astype(bool) & safe_erase
                    cleaned = cv2.inpaint(b_crop, er.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)
                    arr_rgb[gy0:gy1, gx0:gx1] = cleaned
                non_txt_px = b_crop[(ctd_b < 55) & safe_erase]
                eff_bg = np.median(non_txt_px.reshape(-1, 3).astype(np.float32), axis=0) if len(non_txt_px) >= 20 else bg.astype(np.float32)
                lum = float(0.299 * eff_bg[0] + 0.587 * eff_bg[1] + 0.114 * eff_bg[2])
                return {
                    "kind": "bubble",
                    "bg": [int(round(eff_bg[0])), int(round(eff_bg[1])), int(round(eff_bg[2]))],
                    "is_flat": True,
                    "flatness": round(flatness, 3),
                    "lum": lum,
                    "ink_fg": ink_fg,
                    "interior_bbox": interior_bbox,
                    "interior_mask": typeset_mask,
                    "opt": opt,
                }

            dist_b = np.sqrt(((b_crop.astype(np.float32) - bg.astype(np.float32)) ** 2).sum(axis=2))
            ink = (dist_b > 38.0) & safe_erase
            if page_ctd_mask is not None:
                ctd_b = page_ctd_mask[gy0:gy1, gx0:gx1]
                ink = ink | ((ctd_b > 80) & safe_erase)

            ink_fg = self._chromatic_ink(b_crop[ink], bg) if ink.sum() >= 20 else None

            if ink.sum() >= 8:
                k5 = np.ones((5, 5), np.uint8)
                er = cv2.dilate(ink.astype(np.uint8), k5, iterations=1).astype(bool) & safe_erase
                cleaned = cv2.inpaint(b_crop, er.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
                arr_rgb[gy0:gy1, gx0:gx1] = cleaned

            lum = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
            return {
                "kind": "bubble",
                "bg": [int(bg[0]), int(bg[1]), int(bg[2])],
                "is_flat": True,
                "flatness": round(flatness, 3),
                "lum": lum,
                "ink_fg": ink_fg,
                "interior_bbox": interior_bbox,
                "interior_mask": typeset_mask,
                "opt": opt,
            }

        # Track 2: Complex background / floating text_free / open flat panel background -> LaMa GPU inpainting
        # Use generous padding around text_box so LaMa sees clean surrounding texture
        ex2, ey2 = 40, 32
        lx0, ly0 = max(0, tx0 - ex2), max(0, ty0 - ey2)
        lx1, ly1 = min(W, tx1 + ex2), min(H, ty1 + ey2)
        lcrop = arr_rgb[ly0:ly1, lx0:lx1].copy()
        lh, lw = lcrop.shape[:2]

        rx0, ry0 = max(0, tx0 - lx0 - 6), max(0, ty0 - ly0 - 5)
        rx1, ry1 = min(lw, tx1 - lx0 + 6), min(lh, ty1 - ly0 + 5)
        text_region = np.zeros((lh, lw), dtype=bool)
        text_region[ry0:ry1, rx0:rx1] = True

        if is_flat:
            # Flat panel background: erase high-contrast ink cleanly
            ink = self._extract_ink_mask(lcrop, bg, 42.0) & text_region
            if page_ctd_mask is not None:
                lctd = page_ctd_mask[ly0:ly1, lx0:lx1]
                ink = ink | ((lctd > 75) & text_region)
            ink_fg = self._chromatic_ink(lcrop[ink], bg) if ink.sum() >= 20 else None
            if ink.sum() >= 10:
                k7 = np.ones((7, 7), np.uint8)
                er = cv2.dilate(ink.astype(np.uint8), k7, iterations=1)
                cleaned = cv2.inpaint(lcrop, er * 255, 3, cv2.INPAINT_TELEA)
            else:
                cleaned = lcrop
            arr_rgb[ly0:ly1, lx0:lx1] = cleaned
            bg_ref = bg.astype(np.float32)
            lum = float(0.299 * bg_ref[0] + 0.587 * bg_ref[1] + 0.114 * bg_ref[2])
            return {
                "kind": "text_free",
                "bg": [int(bg[0]), int(bg[1]), int(bg[2])],
                "is_flat": True,
                "flatness": round(flatness, 3),
                "lum": lum,
                "ink_fg": ink_fg,
                "opt": opt,
            }

        border_pixels = np.concatenate([
            lcrop[: max(1, ry0), :].reshape(-1, 3),
            lcrop[min(lh, ry1) :, :].reshape(-1, 3),
            lcrop[:, : max(1, rx0)].reshape(-1, 3),
            lcrop[:, min(lw, rx1) :].reshape(-1, 3),
        ], axis=0)
        ring_bg = np.median(border_pixels, axis=0).astype(np.float32) if len(border_pixels) > 0 else bg.astype(np.float32)
        dist_ring = np.sqrt(((lcrop.astype(np.float32) - ring_bg) ** 2).sum(axis=2))
        orig_ink_pixels = lcrop[(dist_ring > 50.0) & text_region]

        mask_bool = None
        box_area = (tx1 - tx0) * (ty1 - ty0)
        lctd = page_ctd_mask[ly0:ly1, lx0:lx1] if page_ctd_mask is not None else None
        if getattr(self.cfg, "refined_mask", True) and getattr(self.cfg, "mask_refine_mode", "auto") == "auto":
            mask_bool = refine_erase_mask(
                lcrop,
                lctd,
                text_region,
                ring_bg,
                mode=getattr(self.cfg, "mask_refine_mode", "auto"),
            )

        if mask_bool is None and lctd is not None:
            ctd_bin = (lctd > 70) & text_region
            if box_area < 0.06 * H * W:
                # For small/medium display captions (e.g. "1945. GERMANY.", "NOW."),
                # union CTD mask with padded text_region so thick drop-shadows erase cleanly.
                combined_m = ctd_bin | text_region
                k7 = np.ones((7, 7), np.uint8)
                mask_bool = cv2.dilate(combined_m.astype(np.uint8), k7, iterations=1).astype(bool)
            elif ctd_bin.sum() >= 20:
                k15 = np.ones((15, 15), np.uint8)
                mask_bool = cv2.dilate(ctd_bin.astype(np.uint8), k15, iterations=1).astype(bool)

        if mask_bool is None:
            stroke_mask = (dist_ring > 45.0) & text_region
            if stroke_mask.sum() < 0.05 * max(1, (rx1 - rx0) * (ry1 - ry0)):
                mask_bool = text_region
            else:
                k9 = np.ones((9, 9), np.uint8)
                mask_bool = cv2.dilate(stroke_mask.astype(np.uint8), k9, iterations=1).astype(bool)

        if abort_if_gpu_needed:
            return {"needs_gpu": True}

        if self.lama is not None:
            cleaned = self._run_lama(lcrop, mask_bool)
        else:
            cleaned = cv2.inpaint(lcrop, mask_bool.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)

        arr_rgb[ly0:ly1, lx0:lx1] = cleaned
        clean_bg = np.median(cleaned[ry0:ry1, rx0:rx1].reshape(-1, 3).astype(np.float32), axis=0)
        lum = float(0.299 * clean_bg[0] + 0.587 * clean_bg[1] + 0.114 * clean_bg[2])
        ink_fg = self._chromatic_ink(orig_ink_pixels, clean_bg)
        return {
            "kind": "text_free",
            "bg": [int(round(clean_bg[0])), int(round(clean_bg[1])), int(round(clean_bg[2]))],
            "is_flat": False,
            "flatness": round(flatness, 3),
            "lum": lum,
            "ink_fg": ink_fg,
            "opt": opt,
        }

    # ------------------------------------------------------------------ post-erase verification
    @staticmethod
    def _fast_erase_metrics(
        orig_rgb: np.ndarray,
        cur_rgb: np.ndarray,
        blk: dict[str, Any],
        meta: dict[str, Any],
    ) -> tuple[float, float, float]:
        """Fast pixel-space check (no NN): returns (coverage, mask_cover, ink_ratio)."""
        H, W = cur_rgb.shape[:2]
        tx0, ty0, tx1, ty1 = [int(v) for v in blk["text_box"]]
        tx0, ty0, tx1, ty1 = max(0, tx0), max(0, ty0), min(W, tx1), min(H, ty1)
        if tx1 - tx0 < 4 or ty1 - ty0 < 4:
            return 1.0, 1.0, 0.0

        diff = np.abs(
            orig_rgb[ty0:ty1, tx0:tx1].astype(np.int16)
            - cur_rgb[ty0:ty1, tx0:tx1].astype(np.int16)
        ).max(axis=2)
        coverage = float((diff > 30).mean())

        mask_cover = 0.0
        ink_ratio = 0.0
        if meta.get("kind") == "bubble" and meta.get("interior_mask") is not None and meta.get("interior_bbox") is not None:
            gx0, gy0, gx1, gy1 = meta["interior_bbox"]
            ix0, iy0 = max(tx0, gx0), max(ty0, gy0)
            ix1, iy1 = min(tx1, gx1), min(ty1, gy1)
            t_area = float(max(1, (tx1 - tx0) * (ty1 - ty0)))
            if ix1 > ix0 and iy1 > iy0:
                interior = meta["interior_mask"]
                sub_mask = interior[iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0]
                mask_cover = float(sub_mask.sum()) / t_area
                eroded = cv2.erode(interior.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                sub_er = eroded[iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0]
                bg_f = np.array(meta["bg"], dtype=np.float32)
                orig_d = np.sqrt(((orig_rgb[iy0:iy1, ix0:ix1].astype(np.float32) - bg_f) ** 2).sum(axis=2))
                cur_d = np.sqrt(((cur_rgb[iy0:iy1, ix0:ix1].astype(np.float32) - bg_f) ** 2).sum(axis=2))
                orig_ink = int(((orig_d > 55.0) & sub_er).sum())
                cur_ink = int(((cur_d > 55.0) & sub_er).sum())
                ink_ratio = (cur_ink / float(orig_ink)) if orig_ink >= 20 else 0.0

        return round(coverage, 3), round(mask_cover, 3), round(ink_ratio, 3)

    @staticmethod
    def _ctd_residual_stats(
        orig_mask: np.ndarray,
        new_mask: np.ndarray,
        text_box: list[int],
    ) -> tuple[float, bool]:
        """Measure surviving CTD text energy ratio and whether original box had text signal."""
        H, W = new_mask.shape[:2]
        tx0, ty0, tx1, ty1 = [int(v) for v in text_box]
        p = 4
        px0, py0, px1, py1 = max(0, tx0 - p), max(0, ty0 - p), min(W, tx1 + p), min(H, ty1 + p)
        if px1 - px0 < 4 or py1 - py0 < 4:
            return 0.0, False
        o = orig_mask[py0:py1, px0:px1].astype(np.float32) / 255.0
        n = new_mask[py0:py1, px0:px1].astype(np.float32) / 255.0
        o_sum = float(o[o > 0.15].sum())
        n_sum = float(n[n > 0.15].sum())
        ratio = n_sum / max(o_sum, 1.0)
        area = float((px1 - px0) * (py1 - py0))
        has_signal = o_sum > 0.004 * area
        return round(ratio, 3), bool(has_signal)

    def _repair_block(
        self,
        arr_rgb: np.ndarray,
        blk: dict[str, Any],
        meta: dict[str, Any],
        mask_cover: float = 0.0,
    ) -> str:
        """Level-1 repair: hard flat fill inside bubbles when mask covers >=85%, full-box LaMa elsewhere."""
        H, W = arr_rgb.shape[:2]
        tx0, ty0, tx1, ty1 = [int(v) for v in blk["text_box"]]

        if meta.get("kind") == "bubble" and meta.get("interior_mask") is not None and mask_cover >= 0.85:
            gx0, gy0, gx1, gy1 = meta["interior_bbox"]
            interior = cv2.erode(meta["interior_mask"].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            region = np.zeros_like(interior)
            p = 8
            rx0, ry0 = max(0, tx0 - p - gx0), max(0, ty0 - p - gy0)
            rx1, ry1 = min(gx1 - gx0, tx1 + p - gx0), min(gy1 - gy0, ty1 + p - gy0)
            if rx1 > rx0 and ry1 > ry0:
                region[ry0:ry1, rx0:rx1] = True
                fill = interior & region
                sub = arr_rgb[gy0:gy1, gx0:gx1]
                sub[fill] = np.array(meta["bg"], dtype=np.uint8)
                return "bubble_flat_fill"

        # Full padded text box -> LaMa with generous context
        p_in, p_ctx = 8, 48
        lx0, ly0 = max(0, tx0 - p_ctx), max(0, ty0 - p_ctx)
        lx1, ly1 = min(W, tx1 + p_ctx), min(H, ty1 + p_ctx)
        lcrop = arr_rgb[ly0:ly1, lx0:lx1].copy()
        m = np.zeros(lcrop.shape[:2], dtype=bool)
        ry0, ry1 = max(0, ty0 - p_in - ly0), min(ly1, ty1 + p_in) - ly0
        rx0, rx1 = max(0, tx0 - p_in - lx0), min(lx1, tx1 + p_in) - lx0
        m[ry0:ry1, rx0:rx1] = True
        if self.lama is not None:
            cleaned = self._run_lama(lcrop, m)
        else:
            cleaned = cv2.inpaint(lcrop, m.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
        arr_rgb[ly0:ly1, lx0:lx1] = cleaned

        bx0, by0 = max(0, tx0) - lx0, max(0, ty0) - ly0
        bx1, by1 = min(W, tx1) - lx0, min(H, ty1) - ly0
        if by1 > by0 and bx1 > bx0:
            clean_bg = np.median(cleaned[by0:by1, bx0:bx1].reshape(-1, 3).astype(np.float32), axis=0)
            meta["bg"] = [int(round(clean_bg[0])), int(round(clean_bg[1])), int(round(clean_bg[2]))]
            meta["lum"] = float(0.299 * clean_bg[0] + 0.587 * clean_bg[1] + 0.114 * clean_bg[2])
        return "lama_full_box"

    def verify_and_repair(
        self,
        orig_rgb: np.ndarray,
        arr_rgb: np.ndarray,
        blocks_meta: list[tuple[dict[str, Any], dict[str, Any]]],
        mask_fn,
        orig_mask: np.ndarray | None = None,
        abort_if_ctd_needed: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Check every erased block for surviving English and escalate:
        residual -> level-1 repair -> (still residual) -> plate fallback / QA warning.
        Mutates arr_rgb and each meta in place; returns QA warnings (or None if GPU/CTD needed).
        """
        if not self.cfg.verify_residual or not blocks_meta:
            return []
        warnings: list[dict[str, Any]] = []

        candidates: list[tuple[dict[str, Any], dict[str, Any], float, float, float, bool]] = []
        for blk, meta in blocks_meta:
            if meta.get("kind") in ("recap", "fill") or meta.get("plate"):
                continue
            cov, mcov, iratio = self._fast_erase_metrics(orig_rgb, arr_rgb, blk, meta)
            fast_bad = (cov < self.cfg.min_erase_coverage) or (
                meta.get("kind") == "bubble" and iratio > 0.28
            )
            candidates.append((blk, meta, cov, mcov, iratio, fast_bad))

        if not candidates:
            return []

        mode = self.cfg.verify_ctd_mode
        need_ctd = (mode == "always") or (
            mode == "auto"
            and any(
                meta.get("kind") == "text_free"
                or fast_bad
                or (meta.get("kind") == "bubble" and mcov < 0.85)
                for _, meta, _, mcov, _, fast_bad in candidates
            )
        )
        if abort_if_ctd_needed and need_ctd and mode != "never":
            return None
        need_ctd = (mask_fn is not None) and need_ctd

        new_mask = None
        if need_ctd:
            if orig_mask is None or orig_mask.shape[:2] != orig_rgb.shape[:2]:
                orig_mask = mask_fn(orig_rgb)
            new_mask = mask_fn(arr_rgb)

        repaired: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        for blk, meta, cov, mcov, iratio, fast_bad in candidates:
            st: dict[str, Any] = {
                "coverage": cov,
                "mask_cover": mcov,
                "ink_ratio": iratio,
            }
            ctd_bad = False
            if need_ctd and new_mask is not None and orig_mask is not None:
                ratio, has_sig = self._ctd_residual_stats(orig_mask, new_mask, blk["text_box"])
                st["ratio"] = ratio
                ctd_bad = has_sig and (ratio > self.cfg.residual_ratio)
            bad = fast_bad or ctd_bad
            st["bad"] = bool(bad)
            meta["residual"] = st
            if bad:
                if abort_if_ctd_needed and not (meta.get("kind") == "bubble" and meta.get("interior_mask") is not None and mcov >= 0.85):
                    return None
                meta["repair"] = self._repair_block(arr_rgb, blk, meta, mask_cover=mcov)
                repaired.append((blk, meta, mcov))

        if not repaired:
            return warnings

        any_lama = any(meta.get("repair") == "lama_full_box" for _, meta, _ in repaired)
        post_mask = None
        if any_lama and mask_fn is not None and mode != "never":
            if orig_mask is None or orig_mask.shape[:2] != orig_rgb.shape[:2]:
                orig_mask = mask_fn(orig_rgb)
            post_mask = mask_fn(arr_rgb)

        for blk, meta, mcov in repaired:
            st_after: dict[str, Any] = {}
            if meta.get("repair") == "lama_full_box" and post_mask is not None and orig_mask is not None:
                ratio, _ = self._ctd_residual_stats(orig_mask, post_mask, blk["text_box"])
                st_after["ratio"] = ratio
                still_bad = ratio > self.cfg.residual_ratio
            else:
                cov2, mcov2, iratio2 = self._fast_erase_metrics(orig_rgb, arr_rgb, blk, meta)
                st_after.update({"coverage": cov2, "mask_cover": mcov2, "ink_ratio": iratio2})
                still_bad = iratio2 > 0.25

            meta["residual_after"] = st_after
            info = {
                "id": blk["id"],
                "text_box": blk["text_box"],
                "en": blk.get("en", ""),
                "zh": blk.get("zh", ""),
                "before": meta["residual"],
                "after": st_after,
            }
            opt = meta.get("opt") or {}
            if still_bad and self.cfg.plate_fallback and not opt.get("no_plate"):
                meta["plate"] = True
                warnings.append({**info, "reason": f"residual_{meta['repair']}_then_plate"})
            elif still_bad:
                warnings.append({**info, "reason": f"residual_after_{meta['repair']}"})
            else:
                warnings.append({**info, "reason": f"repaired_{meta['repair']}", "severity": "info"})
        return warnings
