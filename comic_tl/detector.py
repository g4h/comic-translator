from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass
class DetectedBlock:
    id: str
    kind: str  # "text" or "recap"
    text_box: list[int]  # [x0, y0, x1, y1] pixels
    bubble_box: list[int] | None
    score: float
    panel_idx: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text_box": self.text_box,
            "bubble_box": self.bubble_box,
            "score": round(float(self.score), 4),
            "panel_idx": self.panel_idx,
        }


def _box_area(b: list[int] | tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection(a: list[int], b: list[int]) -> int:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def _iou(a: list[int], b: list[int]) -> float:
    inter = _intersection(a, b)
    if inter <= 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / float(union) if union > 0 else 0.0


def _containment(inner: list[int], outer: list[int]) -> float:
    area = _box_area(inner)
    if area <= 0:
        return 0.0
    return _intersection(inner, outer) / float(area)


def detect_panels(img_rgb: np.ndarray) -> list[list[int]]:
    """Heuristic Western comic panel detector for reading-order sorting."""
    h, w = img_rgb.shape[:2]
    page_area = float(h * w)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    is_gutter = (gray > 235) | (gray < 20)
    fg = (~is_gutter).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    panels: list[list[int]] = []
    for i in range(1, num_labels):
        x, y, pw, ph, _ = stats[i]
        rect_area = pw * ph
        if rect_area < 0.035 * page_area or rect_area > 0.96 * page_area:
            continue
        if pw < w * 0.12 or ph < h * 0.10:
            continue
        panels.append([int(x), int(y), int(x + pw), int(y + ph)])

    if not panels:
        return [[0, 0, w, h]]

    panels.sort(key=lambda b: (b[1], b[0]))
    rows: list[list[list[int]]] = []
    for p in panels:
        placed = False
        for row in rows:
            ry0 = min(r[1] for r in row)
            ry1 = max(r[3] for r in row)
            ov = min(p[3], ry1) - max(p[1], ry0)
            min_h = min(p[3] - p[1], ry1 - ry0)
            if min_h > 0 and ov / float(min_h) > 0.45:
                row.append(p)
                placed = True
                break
        if not placed:
            rows.append([p])

    ordered: list[list[int]] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        ordered.extend(row)
    return ordered


def _assign_panel(box: list[int], panels: list[list[int]]) -> int:
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    best_idx = -1
    best_score = -1.0
    for idx, p in enumerate(panels):
        c = _containment(box, p)
        if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]:
            c += 1.0
        if c > best_score and c > 0.25:
            best_score = c
            best_idx = idx
    return best_idx if best_idx >= 0 else len(panels)


RECAP_MARKERS = (
    "WRITER",
    "ARTIST",
    "EDITOR",
    "LETTERING",
    "COLOR",
    "COVER",
    "ALL RIGHTS RESERVED",
    "TRADEMARKS",
    "CREATED BY",
    "ASSISTANT EDITOR",
    "PRODUCTION DESIGN",
)


class ComicDetector:
    """ONNXRuntime wrapper for comictextdetector.pt.onnx + selective RapidOCR supplement."""

    def __init__(
        self,
        onnx_path: str = "./models/comictextdetector.pt.onnx",
        input_size: int = 1024,
        score_threshold: float = 0.35,
        iou_threshold: float = 0.30,
        min_box_area: int = 350,
        supplement_titles: bool = True,
        recap_pages: tuple[str, ...] | list[str] = ("p001", "p002"),
        recap_min_high_conf: int = 3,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"CTD ONNX weights not found at {self.onnx_path}. Run download_models.py first."
            )
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.min_box_area = min_box_area
        self.supplement_titles = supplement_titles
        self.recap_pages = set(recap_pages)
        self.recap_min_high_conf = recap_min_high_conf
        self._rapid_ocr = None

        # Ensure PyTorch's bundled CUDA 12 / cuDNN 9 DLLs are discoverable by onnxruntime-gpu on Windows
        try:
            import os
            import torch

            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if os.path.isdir(torch_lib) and torch_lib not in os.environ.get("PATH", ""):
                os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

        providers = ort.get_available_providers()
        use_providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
        self.session = ort.InferenceSession(str(self.onnx_path), providers=use_providers or ["CPUExecutionProvider"])
        print(f"[Detector] Active ORT providers: {self.session.get_providers()}", flush=True)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _get_rapid_ocr(self):
        if self._rapid_ocr is None:
            from rapidocr import RapidOCR

            self._rapid_ocr = RapidOCR(
                params={
                    "EngineConfig.onnxruntime.use_cuda": True,
                    "Global.use_cls": False,
                    "Det.limit_side_len": 1152,
                    "Det.box_thresh": 0.45,
                }
            )
        return self._rapid_ocr

    def _preprocess(self, img_rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        H, W = img_rgb.shape[:2]
        sz = self.input_size
        scale = sz / float(max(H, W))
        nh, nw = int(round(H * scale)), int(round(W * scale))
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((sz, sz, 3), dtype=np.float32)
        canvas[:nh, :nw, :] = resized.astype(np.float32) / 255.0
        blob = np.transpose(canvas, (2, 0, 1))[None, ...]
        return blob, scale, nh, nw

    def _parse_outputs(self, outs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        blk_out = None
        mask_out = None
        for arr in outs:
            if arr.ndim == 3 and arr.shape[-1] >= 6:
                blk_out = arr[0]
            elif arr.ndim == 4 and arr.shape[1] == 1:
                mask_out = arr[0, 0]
        if blk_out is None or mask_out is None:
            shapes = [a.shape for a in outs]
            raise RuntimeError(f"Unexpected CTD ONNX output shapes: {shapes}")
        return blk_out, mask_out

    @staticmethod
    def _poly_to_box(poly: Any, W: int, H: int) -> list[int]:
        xs = [int(round(pt[0])) for pt in poly]
        ys = [int(round(pt[1])) for pt in poly]
        return [max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))]

    def _try_detect_recap_page(self, img_rgb: np.ndarray, page_tag: str) -> list[DetectedBlock] | None:
        """Detect Marvel/comic recap & credits pages and group lines into clean paragraphs/rows."""
        H, W = img_rgb.shape[:2]
        res = self._get_rapid_ocr()(img_rgb, use_det=True, use_cls=True, use_rec=True)
        if not res or getattr(res, "boxes", None) is None or not getattr(res, "txts", None):
            return None

        joined = " \n ".join(t.upper() for t in res.txts)
        hits = sum(1 for m in RECAP_MARKERS if m in joined)
        if hits < 2:
            return None

        raw_lines: list[dict[str, Any]] = []
        copyright_y0 = H
        logo_bottom_y = 0

        for poly, txt in zip(res.boxes, res.txts):
            box = self._poly_to_box(poly, W, H)
            lh = box[3] - box[1]
            lw = box[2] - box[0]
            t_up = txt.upper().strip()
            if lh > 0.030 * H:
                logo_bottom_y = max(logo_bottom_y, box[3])
                continue
            if any(k in t_up for k in ("©", "ALL RIGHTS RESERVED", "TRADEMARKS", "WWW.MARVEL.COM")):
                copyright_y0 = min(copyright_y0, box[1])
                continue
            if lw < 20 or lh < 10:
                continue
            raw_lines.append({"box": box, "text": txt.strip(), "lh": lh})

        # Keep lines below giant title/masthead logo (if any) and strictly above copyright fine print
        kept_lines = [
            ln for ln in raw_lines
            if ln["box"][1] > logo_bottom_y and ln["box"][3] < copyright_y0 - 4
        ]
        if not kept_lines:
            return None

        # Step 1: Merge lines sharing the same horizontal row
        kept_lines.sort(key=lambda l: (l["box"][1], l["box"][0]))
        rows: list[dict[str, Any]] = []
        for ln in kept_lines:
            b = ln["box"]
            placed = False
            for r in rows:
                rb = r["box"]
                ov_y = min(b[3], rb[3]) - max(b[1], rb[1])
                min_h = min(b[3] - b[1], rb[3] - rb[1])
                if min_h > 0 and ov_y / float(min_h) >= 0.45:
                    rb[0] = min(rb[0], b[0])
                    rb[1] = min(rb[1], b[1])
                    rb[2] = max(rb[2], b[2])
                    rb[3] = max(rb[3], b[3])
                    r["texts"].append(ln["text"])
                    r["lh"] = max(r["lh"], ln["lh"])
                    placed = True
                    break
            if not placed:
                rows.append({"box": list(b), "texts": [ln["text"]], "lh": ln["lh"]})

        # Step 2: Merge consecutive body-paragraph rows while keeping credit/warning rows separate
        def _is_credit_or_warn(r: dict[str, Any]) -> bool:
            txt = " ".join(r["texts"])
            up = txt.upper()
            if "★" in txt or "*WARNING" in up or "CREATED BY" in up:
                return True
            if any(k in up for k in ("WRITER", "ARTIST", "EDITOR", "LETTERING", "COVER", "PRODUCTION", "PRODUCER")):
                return True
            return False

        paragraphs: list[list[int]] = []
        cur_box: list[int] | None = None
        cur_lh = 0.0
        cur_credit = False

        for r in rows:
            rb = r["box"]
            rw = rb[2] - rb[0]
            is_cw = _is_credit_or_warn(r)
            if cur_box is None:
                cur_box = list(rb)
                cur_lh = float(r["lh"])
                cur_credit = is_cw
                continue

            v_gap = rb[1] - cur_box[3]
            ov_x = min(rb[2], cur_box[2]) - max(rb[0], cur_box[0])
            min_w = min(rw, cur_box[2] - cur_box[0])
            same_style = (not cur_credit) and (not is_cw) and (max(r["lh"], cur_lh) / max(1.0, min(r["lh"], cur_lh)) <= 1.35)
            # Merge paragraph lines when vertically close and horizontally overlapping
            if (
                same_style
                and (cur_box[2] - cur_box[0]) > 0.42 * W
                and -6 <= v_gap <= 0.55 * cur_lh
                and min_w > 0
                and ov_x / float(min_w) >= 0.55
            ):
                cur_box[0] = min(cur_box[0], rb[0])
                cur_box[1] = min(cur_box[1], rb[1])
                cur_box[2] = max(cur_box[2], rb[2])
                cur_box[3] = max(cur_box[3], rb[3])
            else:
                paragraphs.append(cur_box)
                cur_box = list(rb)
                cur_lh = float(r["lh"])
                cur_credit = is_cw

        if cur_box is not None:
            paragraphs.append(cur_box)

        blocks: list[DetectedBlock] = []
        for idx, pbox in enumerate(paragraphs):
            blocks.append(
                DetectedBlock(
                    id=f"{page_tag}_b{idx:02d}",
                    kind="recap",
                    text_box=pbox,
                    bubble_box=None,
                    score=0.95,
                    panel_idx=0,
                )
            )
        return blocks

    @staticmethod
    def _edge_distance(a: list[int], b: list[int]) -> float:
        dx = max(0, max(a[0] - b[2], b[0] - a[2]))
        dy = max(0, max(a[1] - b[3], b[1] - a[3]))
        return float((dx * dx + dy * dy) ** 0.5)

    @staticmethod
    def _is_valid_english_caption(txt: str, score: float) -> bool:
        import re

        if score < 0.80:
            return False
        t = txt.strip()
        if not t:
            return False
        if any("\u4e00" <= ch <= "\u9fff" for ch in t):
            return False
        words = re.findall(r"[A-Za-z]{3,}", t)
        if not words:
            return False
        noise = {
            "MARVEL", "COMICS", "COMIC", "LTD", "INC", "CORP", "LLC", "DIGITAL",
            "EMPIRE", "WWW", "HTTP", "HTTPS", "COM", "PRINTED", "ALL", "RIGHTS",
            "RESERVED", "TRADEMARK", "COPYRIGHT", "TM",
        }
        sfx = {
            "BOOM", "BANG", "POW", "BAM", "KRAAK", "KRAKOOM", "KABOOM", "WHOOSH",
            "SWOOSH", "SLASH", "SNIKT", "THWIP", "BAMF", "ZAP", "CRACK", "SMASH",
            "CRASH", "SLAM", "THUD", "THUMP", "CLANK", "CLANG", "ROAR", "GRRR",
            "ARGH", "AAARGH", "FTOOM", "FOOM", "FWOOSH", "SNAP", "POP", "CLICK",
            "WHOA", "SHHH", "HISS", "SPLASH", "SPLAT", "CRUNCH", "WHAM", "BLAM",
        }
        meaningful = []
        for w in words:
            wu = w.upper()
            if wu in noise or wu in sfx or len(set(wu)) == 1:
                continue
            if re.search(r"(.)\1{2,}", wu):
                continue
            meaningful.append(w)
        return bool(meaningful)

    def _supplement_captions_rapidocr(
        self,
        img_rgb: np.ndarray,
        mask_u8: np.ndarray,
        existing_kept: list[tuple[list[int], float]],
    ) -> list[tuple[list[int], float]]:
        """Use RapidOCR det (+ selective rec for near-caption display titles) to catch missed captions."""
        H, W = img_rgb.shape[:2]
        ocr = self._get_rapid_ocr()
        # Run detection at 0.5x scale (maps cleanly back to full res) for lower latency & memory
        scale = 0.5 if max(H, W) >= 1600 else 1.0
        det_img = cv2.resize(img_rgb, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_rgb
        inv_scale = 1.0 / scale
        det_res = ocr(det_img, use_det=True, use_cls=False, use_rec=False)
        if not det_res or det_res.boxes is None:
            return []

        raw_boxes: list[list[int]] = []
        weak_near_polys: list[tuple[Any, list[int]]] = []
        for poly in det_res.boxes:
            scaled_poly = poly * inv_scale if scale < 1.0 else poly
            box = self._poly_to_box(scaled_poly, W, H)
            bw, bh = box[2] - box[0], box[3] - box[1]
            # Filter tiny noise and giant 3D display logos, while allowing location titles like TITAN / AVENGERS MOUNTAIN.
            if bw < 28 or bh < 16:
                continue
            if bh > 0.048 * H:
                continue
            if any(_containment(box, kbox) >= 0.35 or _iou(box, kbox) >= 0.25 for kbox, _ in existing_kept):
                continue
            # Primary check: CTD pixel text mask evidence inside box
            roi_mask = mask_u8[box[1] : box[3], box[0] : box[2]]
            has_mask = roi_mask.size > 0 and roi_mask.max() >= 45 and roi_mask.mean() >= 5.0
            if has_mask:
                if bh <= 0.028 * H:
                    raw_boxes.append(box)
                else:
                    weak_near_polys.append((poly, box))
                continue
            # Secondary check: defer weak-mask candidates for proximity check against kept + mask-verified boxes
            if bh <= 0.048 * H:
                weak_near_polys.append((poly, box))

        # Verify weak-mask candidates that sit close to either CTD blocks OR accepted RapidOCR captions
        if weak_near_polys:
            anchors = [kbox for kbox, _ in existing_kept] + list(raw_boxes)
            weak_near_polys = [
                (poly, box)
                for poly, box in weak_near_polys
                if anchors and min(self._edge_distance(box, abox) for abox in anchors) <= 65.0
            ]
        if weak_near_polys:
            try:
                polys_arr = np.array([p * inv_scale if scale < 1.0 else p for p, _ in weak_near_polys], dtype=np.float32)
                crops = ocr.crop_text_regions(img_rgb, polys_arr)
                if crops:
                    rec_out = ocr.recognize_txt(crops)
                    if rec_out is not None and rec_out.txts:
                        for (_, box), txt, sc in zip(weak_near_polys, rec_out.txts, rec_out.scores):
                            if self._is_valid_english_caption(txt, float(sc)):
                                raw_boxes.append(box)
            except Exception:
                pass

        if not raw_boxes:
            return []

        # Cluster nearby det-only lines vertically/horizontally (e.g. "1945." + "GERMANY.", "AVENGERS" + "MOUNTAIN.")
        raw_boxes.sort(key=lambda b: (b[1], b[0]))
        clusters: list[list[int]] = []
        for b in raw_boxes:
            bw, bh = b[2] - b[0], b[3] - b[1]
            placed = False
            for cb in clusters:
                cbh = cb[3] - cb[1]
                h_ov = min(b[2], cb[2]) - max(b[0], cb[0])
                h_gap = max(b[0] - cb[2], cb[0] - b[2])
                v_gap = b[1] - cb[3]
                if h_ov > 0 and -0.4 * bh <= v_gap <= 0.65 * max(bh, cbh):
                    cb[0] = min(cb[0], b[0])
                    cb[1] = min(cb[1], b[1])
                    cb[2] = max(cb[2], b[2])
                    cb[3] = max(cb[3], b[3])
                    placed = True
                    break
                if min(b[3], cb[3]) - max(b[1], cb[1]) > 0.45 * min(bh, cbh) and h_gap <= 35:
                    cb[0] = min(cb[0], b[0])
                    cb[1] = min(cb[1], b[1])
                    cb[2] = max(cb[2], b[2])
                    cb[3] = max(cb[3], b[3])
                    placed = True
                    break
            if not placed:
                clusters.append(list(b))

        out: list[tuple[list[int], float]] = []
        for cb in clusters:
            if _box_area(cb) >= max(self.min_box_area, 500):
                out.append((cb, 0.55))
        return out

    def _infer(self, img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Run CTD once; return (raw blk detections, full-res uint8 text mask, scale)."""
        H, W = img_rgb.shape[:2]
        blob, scale, nh, nw = self._preprocess(img_rgb)
        outs = self.session.run(self.output_names, {self.input_name: blob})
        blk_raw, mask_raw = self._parse_outputs(outs)
        mask_crop = np.clip(mask_raw[:nh, :nw], 0.0, 1.0)
        mask_full = cv2.resize(mask_crop, (W, H), interpolation=cv2.INTER_LINEAR)
        mask_u8 = (mask_full * 255.0).round().astype(np.uint8)
        return blk_raw, mask_u8, scale

    def predict_mask(self, img_rgb: np.ndarray) -> np.ndarray:
        """Pixel-level text probability mask (uint8, page resolution). Used to verify erasure."""
        return self._infer(img_rgb)[1]

    def detect_page(
        self,
        image_path: str,
        page_tag: str,
        mask_out_path: str | Path | None = None,
    ) -> dict[str, Any]:
        img_rgb = np.array(Image.open(image_path).convert("RGB"))
        H, W = img_rgb.shape[:2]
        blk_raw, mask_u8, scale = self._infer(img_rgb)
        if mask_out_path is not None:
            mp = Path(mask_out_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mp), mask_u8)

        # Parse YOLOv5 blk detections
        obj_conf = blk_raw[:, 4]
        if blk_raw.shape[1] > 5:
            cls_conf = blk_raw[:, 5:].max(axis=1)
            scores = obj_conf * cls_conf
        else:
            scores = obj_conf

        keep_idx = np.where(scores >= self.score_threshold)[0]
        candidates: list[tuple[list[int], float]] = []
        inv_scale = 1.0 / scale
        for idx in keep_idx:
            cx, cy, bw, bh = blk_raw[idx, :4]
            x0 = int(round((cx - bw * 0.5) * inv_scale))
            y0 = int(round((cy - bh * 0.5) * inv_scale))
            x1 = int(round((cx + bw * 0.5) * inv_scale))
            y1 = int(round((cy + bh * 0.5) * inv_scale))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            box = [x0, y0, x1, y1]
            if _box_area(box) < self.min_box_area:
                continue
            if (x1 - x0) > W * 0.52 and (y1 - y0) > H * 0.16:
                continue
            candidates.append((box, float(scores[idx])))

        # Check if this is a Marvel/comic Recap & Credits page
        high_conf_blk = sum(1 for _, sc in candidates if sc >= 0.75)
        if page_tag in self.recap_pages or high_conf_blk < self.recap_min_high_conf:
            recap_blocks = self._try_detect_recap_page(img_rgb, page_tag)
            if recap_blocks:
                return {
                    "page": page_tag,
                    "width": W,
                    "height": H,
                    "panels": [[0, 0, W, H]],
                    "mask_file": str(mask_out_path) if mask_out_path is not None else None,
                    "blocks": [b.to_dict() for b in recap_blocks],
                    "is_recap": True,
                }

        # NMS + containment dedup on CTD blk boxes (tightened to avoid double-bubble overlaps)
        dedup_iou = min(self.iou_threshold, 0.30)
        candidates.sort(key=lambda x: x[1], reverse=True)
        kept: list[tuple[list[int], float]] = []
        for box, sc in candidates:
            dup = False
            for kbox, _ in kept:
                if (
                    _iou(box, kbox) > dedup_iou
                    or _containment(box, kbox) > 0.45
                    or _containment(kbox, box) > 0.45
                ):
                    dup = True
                    break
            if not dup:
                kept.append((box, sc))

        # Supplement standalone/near-caption display titles missed by CTD blk (using RapidOCR)
        if self.supplement_titles:
            supp = self._supplement_captions_rapidocr(img_rgb, mask_u8, kept)
            for box, sc in supp:
                dup = any(
                    _iou(box, kbox) > dedup_iou
                    or _containment(box, kbox) > 0.45
                    or _containment(kbox, box) > 0.45
                    for kbox, _ in kept
                )
                if not dup:
                    kept.append((box, sc))

        panels = detect_panels(img_rgb)
        blocks: list[DetectedBlock] = []
        for tbox, sc in kept:
            p_idx = _assign_panel(tbox, panels)
            blocks.append(
                DetectedBlock(
                    id="",
                    kind="text",
                    text_box=tbox,
                    bubble_box=None,
                    score=sc,
                    panel_idx=p_idx,
                )
            )

        blocks.sort(key=lambda b: (b.panel_idx, b.text_box[1] // 45, b.text_box[0]))
        for idx, blk in enumerate(blocks):
            blk.id = f"{page_tag}_b{idx:02d}"

        return {
            "page": page_tag,
            "width": W,
            "height": H,
            "panels": panels,
            "mask_file": str(mask_out_path) if mask_out_path is not None else None,
            "blocks": [b.to_dict() for b in blocks],
        }
