from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from comic_tl.archive import discover_batch_inputs, export_cbz, export_epub, export_pdf, extract_archive
from comic_tl.config import AppConfig, InpainterConfig, TypesetterConfig
from comic_tl.detector import ComicDetector
from comic_tl.inpainter import ComicInpainter
from comic_tl.ocr import RapidOcrWrapper, SharedQwenVL, run_ocr_on_pages
from comic_tl.style import estimate_block_style
from comic_tl.translator import GlossaryResolver, load_glossary, sanitize_translation, translate_pages
from comic_tl.typesetter import draw_cover_credit, typeset_page


def _box_inter_ratio_and_iou(a: list[int], b: list[int]) -> tuple[float, float]:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    iou = inter / max(1.0, area_a + area_b - inter)
    min_ratio = inter / min(area_a, area_b)
    return min_ratio, iou


def _norm_txt(s: str) -> str:
    return "".join(ch for ch in (s or "") if ch.isalnum() or "\u4e00" <= ch <= "\u9fff").lower()


def _is_degenerate_repeat_banner(blk: dict[str, Any], zh: str) -> bool:
    """Skip hallucinated repetitive SFX loops (e.g. 'HAHAHAHAHAHA...')."""
    import re

    en_clean = _norm_txt(blk.get("en", ""))
    zh_clean = _norm_txt(zh)
    rep_rx = re.compile(r"(.{1,4}?)\1{7,}")
    if len(en_clean) >= 20 and (len(set(en_clean)) <= 4 or rep_rx.search(en_clean)):
        return True
    if len(zh_clean) >= 20 and (len(set(zh_clean)) <= 4 or rep_rx.search(zh_clean)):
        return True
    tb = blk.get("text_box")
    if not tb or len(tb) != 4:
        return False
    bw = max(1, tb[2] - tb[0])
    bh = max(1, tb[3] - tb[1])
    if bw / float(bh) > 12.0:
        sample = en_clean if len(en_clean) >= len(zh_clean) else zh_clean
        if not sample or (len(sample) >= 12 and (len(set(sample)) <= 4 or rep_rx.search(sample))):
            return True
    return False


def dedup_overlapping_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove redundant overlapping blocks (including merged double-bubble duplicates)."""
    n = len(blocks)
    if n <= 1:
        return blocks

    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        bi = blocks[i].get("text_box")
        if not bi:
            continue
        for j in range(i + 1, n):
            bj = blocks[j].get("text_box")
            if not bj:
                continue
            mr, iou = _box_inter_ratio_and_iou(bi, bj)
            if mr >= 0.45 or iou >= 0.30:
                adj[i].add(j)
                adj[j].add(i)

    drop: set[int] = set()
    # Pass 1: drop redundant "bridge/merged" boxes overlapping 2+ mutually-disjoint boxes
    for i in range(n):
        if i in drop:
            continue
        nbrs = [j for j in adj[i] if j not in drop]
        if len(nbrs) < 2:
            continue
        zi = _norm_txt(blocks[i].get("zh", ""))
        matched_cnt = 0
        for j in nbrs:
            zj = _norm_txt(blocks[j].get("zh", ""))
            if zj and (zj in zi or zj[: min(4, len(zj))] in zi):
                matched_cnt += 1
        disjoint_pair = any(
            (nbrs[a] not in adj[nbrs[b]])
            for a in range(len(nbrs))
            for b in range(a + 1, len(nbrs))
        )
        if disjoint_pair and matched_cnt >= 2:
            drop.add(i)

    # Pass 2: resolve remaining pairwise overlaps by keeping higher score (tiebreak: longer text)
    order = sorted(
        (i for i in range(n) if i not in drop),
        key=lambda i: (float(blocks[i].get("score", 0.0)), len(_norm_txt(blocks[i].get("zh", "")))),
        reverse=True,
    )
    kept_idx: list[int] = []
    for i in order:
        bi = blocks[i]["text_box"]
        if any(
            (lambda mr, iou: mr >= 0.45 or iou >= 0.30)(*_box_inter_ratio_and_iou(bi, blocks[k]["text_box"]))
            for k in kept_idx
        ):
            drop.add(i)
        else:
            kept_idx.append(i)

    return [blk for idx, blk in enumerate(blocks) if idx not in drop]


def _save_qa_crop_fn(
    orig_rgb: np.ndarray,
    final_rgb: np.ndarray,
    text_box: list[int],
    out_path: Path,
    pad: int = 45,
) -> None:
    H, W = final_rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in text_box]
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
        return
    cw, ch = cx1 - cx0, cy1 - cy0
    div = 4
    canvas = Image.new("RGB", (cw * 2 + div, ch), (220, 40, 40))
    canvas.paste(Image.fromarray(orig_rgb[cy0:cy1, cx0:cx1]), (0, 0))
    canvas.paste(Image.fromarray(final_rgb[cy0:cy1, cx0:cx1]), (cw + div, 0))
    canvas.save(out_path, quality=88)


def _prepare_active_blocks(
    p_data: dict[str, Any],
    fills_map: dict[str, Any],
    extra_map: dict[str, Any],
    blocks_patch_map: dict[str, Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    tag = p_data["page"]
    tag_num = tag.lstrip("p")
    page_fills = list(fills_map.get(tag, []))
    if tag_num != tag:
        page_fills.extend(fills_map.get(tag_num, []))

    raw_blocks = list(p_data.get("blocks", []))
    extra_blocks = list(extra_map.get(tag, []))
    if tag_num != tag:
        extra_blocks.extend(extra_map.get(tag_num, []))
    for e_idx, eb in enumerate(extra_blocks):
        eb_copy = dict(eb)
        if "text_box" not in eb_copy and "box" in eb_copy:
            eb_copy["text_box"] = eb_copy["box"]
        eb_copy.setdefault("id", f"{tag}_extra{e_idx:02d}")
        eb_copy.setdefault("kind", "text")
        raw_blocks.append(eb_copy)

    active_blocks: list[dict[str, Any]] = []
    for blk in raw_blocks:
        patch = blocks_patch_map.get(blk.get("id", ""), {})
        if patch.get("skip") or blk.get("skip"):
            continue
        zh = patch["zh"] if "zh" in patch else blk.get("zh", "")
        zh = sanitize_translation(str(zh), str(blk.get("en", "")))
        if not zh.strip():
            continue
        tbox = patch.get("text_box") or patch.get("box") or blk.get("text_box") or blk.get("box")
        if not tbox:
            continue
        tbox_i = [int(v) for v in tbox]
        if _is_degenerate_repeat_banner({**blk, "text_box": tbox_i}, zh):
            continue
        merged_opt = {**(blk.get("opt") or {}), **(patch.get("opt") or {})}
        active_blocks.append({**blk, "text_box": tbox_i, "zh": zh, "opt": merged_opt})

    if len(active_blocks) > 1:
        active_blocks = dedup_overlapping_blocks(active_blocks)
    return page_fills, active_blocks


# Per-process cached pure-CPU inpainter (zero CUDA usage, Windows spawn-safe)
_CPU_INPAINTER_CACHE: dict[str, ComicInpainter] = {}


def _resize_for_output(arr_out: np.ndarray, scale_pct: int) -> Image.Image:
    """Convert RGB array to PIL Image and optionally downscale with Lanczos."""
    img = Image.fromarray(arr_out)
    pct = int(scale_pct or 100)
    if pct >= 100 or pct <= 0:
        return img
    w, h = img.size
    nw = max(1, int(round(w * pct / 100.0)))
    nh = max(1, int(round(h * pct / 100.0)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def _save_page_image(
    arr_out: np.ndarray,
    dest: Path,
    image_format: str = "jpg",
    jpeg_quality: int = 94,
    scale_pct: int = 100,
    icc_profile: bytes | None = None,
) -> None:
    """Save rendered page in jpg/png/webp with optional downscale and ICC profile preservation."""
    img = _resize_for_output(arr_out, scale_pct)
    fmt = (image_format or "jpg").lower()
    kwargs: dict[str, Any] = {}
    if icc_profile:
        kwargs["icc_profile"] = icc_profile
    if fmt == "png":
        img.save(dest, format="PNG", compress_level=6, **kwargs)
    elif fmt == "webp":
        img.save(dest, format="WEBP", quality=jpeg_quality, method=4, **kwargs)
    else:
        img.save(dest, format="JPEG", quality=jpeg_quality, subsampling=0, **kwargs)


def _cpu_render_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Attempt to render a single page purely on CPU without touching CUDA.

    Returns status="needs_gpu" immediately if any block requires LaMa or CTD residual check.
    """
    idx = int(job["idx"])
    tag = job["tag"]
    src_path = job["src_path"]
    out_img_path = Path(job["out_img_path"])
    qa_dir = Path(job["qa_dir"])
    mask_path = job["mask_path"]
    page_fills = job["page_fills"]
    active_blocks = job["active_blocks"]
    inp_cfg_dict = job["inpainter_cfg"]
    ts_cfg_dict = job["typesetter_cfg"]
    font_bold = job["font_bold"]
    jpeg_quality = int(job["jpeg_quality"])
    image_format = str(job.get("image_format", "jpg"))
    preserve_icc = bool(job.get("preserve_icc", True))
    output_scale = int(job.get("output_scale", 100))
    save_crops = bool(job["save_crops"])
    verify = bool(job["verify"])
    cover_credit = job.get("cover_credit")

    inp_key = json.dumps(inp_cfg_dict, sort_keys=True)
    inp = _CPU_INPAINTER_CACHE.get(inp_key)
    if inp is None:
        inp = ComicInpainter(InpainterConfig.model_validate(inp_cfg_dict), device="cpu", load_lama=False)
        _CPU_INPAINTER_CACHE[inp_key] = inp

    ts_cfg = TypesetterConfig.model_validate(ts_cfg_dict)
    with Image.open(src_path) as src_im:
        icc_profile = src_im.info.get("icc_profile") if preserve_icc else None
        arr = np.array(src_im.convert("RGB"))
    H, W = arr.shape[:2]

    page_ctd_mask = None
    if mask_path and Path(mask_path).exists():
        page_ctd_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    orig = arr.copy() if (active_blocks or page_fills) else None

    for item in page_fills:
        fx0, fy0, fx1, fy1, col = item
        ax0, ay0 = max(0, int(fx0)), max(0, int(fy0))
        ax1, ay1 = min(W, int(fx1)), min(H, int(fy1))
        if ax1 > ax0 and ay1 > ay0:
            arr[ay0:ay1, ax0:ax1] = np.array(col, dtype=np.uint8)

    page_warnings: list[dict[str, Any]] = []
    page_repairs: list[dict[str, Any]] = []

    if active_blocks:
        all_tboxes = [b["text_box"] for b in active_blocks]
        blocks_meta = []
        for blk in active_blocks:
            meta = inp.inpaint_block(
                arr,
                blk,
                page_ctd_mask=page_ctd_mask,
                other_text_boxes=all_tboxes,
                abort_if_gpu_needed=True,
            )
            if meta.get("needs_gpu"):
                return {"idx": idx, "status": "needs_gpu"}
            blocks_meta.append((blk, meta))

        if verify:
            v_res = inp.verify_and_repair(
                orig,
                arr,
                blocks_meta,
                mask_fn=None,
                orig_mask=page_ctd_mask,
                abort_if_ctd_needed=True,
            )
            if v_res is None:
                return {"idx": idx, "status": "needs_gpu"}
            for w in v_res:
                w["page"] = tag
                (page_repairs if w.get("severity") == "info" else page_warnings).append(w)

        styles = None
        if getattr(ts_cfg, "style_fidelity", True) and orig is not None:
            rot_max = float(getattr(ts_cfg, "rotation_max_deg", 25.0))
            styles = {
                blk["id"]: estimate_block_style(orig, blk, page_ctd_mask=page_ctd_mask, meta=meta, rotation_max_deg=rot_max)
                for blk, meta in blocks_meta
            }
        arr, ts_warns = typeset_page(arr, blocks_meta, ts_cfg, font_bold_path=font_bold, styles=styles)
        for w in ts_warns:
            w["page"] = tag
            page_warnings.append(w)

        if save_crops and orig is not None:
            saved_warn_ids: set[str] = set()
            for w in page_warnings:
                wid = w["id"]
                tbox = w.get("text_box")
                if not tbox:
                    continue
                if wid not in saved_warn_ids:
                    _save_qa_crop_fn(orig, arr, tbox, qa_dir / f"{wid}.jpg")
                    saved_warn_ids.add(wid)
                w["qa_crop"] = f"qa/{wid}.jpg"
            for r in page_repairs:
                rid = r["id"]
                tbox = r.get("text_box")
                if not tbox:
                    continue
                _save_qa_crop_fn(orig, arr, tbox, qa_dir / f"repaired_{rid}.jpg")
                r["qa_crop"] = f"qa/repaired_{rid}.jpg"

    if cover_credit:
        arr = draw_cover_credit(
            arr,
            text=cover_credit["text"],
            font_path=font_bold,
            corner=cover_credit["corner"],
        )

    _save_page_image(
        arr,
        out_img_path,
        image_format=image_format,
        jpeg_quality=jpeg_quality,
        scale_pct=output_scale,
        icc_profile=icc_profile,
    )
    return {"idx": idx, "status": "done", "warnings": page_warnings, "repairs": page_repairs}


class ComicPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._detector: ComicDetector | None = None
        self._qwen_vl: SharedQwenVL | None = None
        self._rapid_ocr: RapidOcrWrapper | None = None
        self._inpainter: ComicInpainter | None = None

    def get_detector(self) -> ComicDetector:
        if self._detector is None:
            self._detector = ComicDetector(
                onnx_path=self.cfg.detector.onnx_path,
                input_size=self.cfg.detector.input_size,
                score_threshold=self.cfg.detector.score_threshold,
                iou_threshold=self.cfg.detector.iou_threshold,
                min_box_area=self.cfg.detector.min_box_area,
                supplement_titles=getattr(self.cfg.detector, "supplement_titles", True),
                recap_pages=self.cfg.detector.recap_pages,
                recap_min_high_conf=self.cfg.detector.recap_min_high_conf,
            )
        return self._detector

    def get_qwen_vl(self) -> SharedQwenVL:
        if self._qwen_vl is None:
            self._qwen_vl = SharedQwenVL(
                model_id=self.cfg.ocr.qwen_model_id,
                device=self.cfg.device,
            )
        return self._qwen_vl

    def unload_detector(self) -> None:
        if self._detector is not None:
            if getattr(self._detector, "_rapid_ocr", None) is not None:
                del self._detector._rapid_ocr
                self._detector._rapid_ocr = None
            del self._detector
            self._detector = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_qwen_vl(self) -> None:
        if self._qwen_vl is not None:
            del self._qwen_vl
            self._qwen_vl = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_inpainter(self) -> None:
        if self._inpainter is not None:
            if getattr(self._inpainter, "lama", None) is not None:
                del self._inpainter.lama
                self._inpainter.lama = None
            del self._inpainter
            self._inpainter = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def get_rapid_ocr(self) -> RapidOcrWrapper:
        if self._rapid_ocr is None:
            self._rapid_ocr = RapidOcrWrapper()
        return self._rapid_ocr

    def get_inpainter(self) -> ComicInpainter:
        if self._inpainter is None:
            self._inpainter = ComicInpainter(self.cfg.inpainter, device=self.cfg.device)
        return self._inpainter

    @staticmethod
    def _read_json(path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _load_overrides(work: Path) -> dict[str, Any]:
        ov_path = work / "overrides.json"
        if not ov_path.exists():
            return {}
        with open(ov_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _save_qa_crop(
        orig_rgb: np.ndarray,
        final_rgb: np.ndarray,
        text_box: list[int],
        out_path: Path,
        pad: int = 45,
    ) -> None:
        _save_qa_crop_fn(orig_rgb, final_rgb, text_box, out_path, pad=pad)

    def prepare_front_stages(
        self,
        input_path: str | Path,
        out_dir: str | Path,
        force: bool = False,
        stop_after: str | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        gpu_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
        """Run Stage 1 (Extract) + Stage 2A (Detect) + Stage 2B (OCR) cleanly with GPU locking."""
        def _emit(stage: str, msg: str, current: int = 0, total: int = 0) -> None:
            print(msg, flush=True)
            if on_progress is not None:
                on_progress({"stage": stage, "message": msg, "current": current, "total": total, "issue": Path(input_path).name})

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("任务已被用户安全中止")

        t_start = time.time()
        inp = Path(input_path)
        work = Path(out_dir)
        work.mkdir(parents=True, exist_ok=True)

        src_dir = work / "src"
        masks_dir = work / "masks"
        detect_json = work / "01_detect.json"
        ocr_json = work / "02_ocr.json"
        self._write_json(work / "issue_meta.json", {"source": str(inp.resolve()), "name": inp.stem})

        # Stage 1: Extract archive / collect pages (pure CPU/disk, no GPU lock needed)
        _check_cancel()
        t0 = time.time()
        _emit("extract", f"[1. 解压] 正在解压/读取: {inp.name}", 0, 1)
        page_files = extract_archive(
            inp,
            src_dir,
            sevenzip_exe=self.cfg.archive.sevenzip_exe,
            ignore_patterns=self.cfg.archive.ignore_patterns,
        )
        page_tags = [f"p{idx:03d}" for idx in range(len(page_files))]
        page_map = {tag: str(p) for tag, p in zip(page_tags, page_files)}
        t_extract = time.time() - t0
        _emit("extract", f"[1. 解压] {len(page_files)} 页已就绪 ({t_extract:.2f}s)", 1, 1)

        lock_ctx = gpu_lock if gpu_lock is not None else contextlib.nullcontext()

        # Stage 2A + 2B under GPU lock (never fights with tail book's GPU LaMa/CTD)
        t_det = 0.0
        t_ocr = 0.0
        with lock_ctx:
            # Make sure LaMa from a previous tail book is unloaded before Qwen3-VL loads
            if self.cfg.ocr.engine in ("qwen_vl", "hybrid"):
                self.unload_inpainter()

            _check_cancel()
            t0 = time.time()
            if force or not detect_json.exists():
                det = self.get_detector()
                pages_detect: list[dict[str, Any]] = []
                n_pages = len(page_files)
                for idx, (tag, fpath) in enumerate(zip(page_tags, page_files)):
                    _check_cancel()
                    if idx == 0 and self.cfg.archive.skip_cover:
                        img_tmp = Image.open(fpath)
                        pages_detect.append(
                            {
                                "page": tag,
                                "width": img_tmp.width,
                                "height": img_tmp.height,
                                "panels": [],
                                "mask_file": None,
                                "blocks": [],
                                "skipped_cover": True,
                            }
                        )
                        continue
                    pages_detect.append(
                        det.detect_page(str(fpath), tag, mask_out_path=masks_dir / f"{tag}.png")
                    )
                    if (idx + 1) % 20 == 0 or (idx + 1) == n_pages:
                        _emit("detect", f"[2. 检测] {inp.name} 检测中 {idx + 1}/{n_pages}", idx + 1, n_pages)
                self._write_json(detect_json, pages_detect)
                t_det = time.time() - t0
                total_b = sum(len(p["blocks"]) for p in pages_detect)
                _emit("detect", f"[2. 检测] {inp.name} 检测完成: {total_b} 块 / {n_pages} 页 ({t_det:.2f}s)", n_pages, n_pages)
            else:
                pages_detect = self._read_json(detect_json)
                _emit("detect", f"[2. 检测] 复用缓存 {detect_json.name}", len(pages_detect), len(pages_detect))

            if stop_after == "detect":
                return {"status": "stopped_after_detect", "work_dir": str(work)}

            if self.cfg.ocr.engine in ("qwen_vl", "hybrid"):
                self.unload_detector()

            _check_cancel()
            t0 = time.time()
            if force or not ocr_json.exists():
                qwen = self.get_qwen_vl() if self.cfg.ocr.engine == "qwen_vl" else None
                rapid = self.get_rapid_ocr() if self.cfg.ocr.engine in ("rapidocr", "hybrid") else None
                _emit("ocr", f"[3. OCR] {inp.name} OCR 启动 ({self.cfg.ocr.engine})...", 0, 1)
                pages_ocr, self._qwen_vl = run_ocr_on_pages(
                    pages_detect=pages_detect,
                    page_paths=page_map,
                    engine_name=self.cfg.ocr.engine,
                    qwen_vl=qwen,
                    rapid_ocr=rapid,
                    qwen_model_id=self.cfg.ocr.qwen_model_id,
                    device=self.cfg.device,
                    batch_size=self.cfg.ocr.batch_size,
                    max_new_tokens=self.cfg.ocr.max_new_tokens,
                    crop_padding_px=self.cfg.ocr.crop_padding_px,
                    hybrid_conf_threshold=getattr(self.cfg.ocr, "hybrid_conf_threshold", 0.92),
                    progress_cb=lambda d, tot: _emit("ocr", f"[3. OCR] {inp.name} OCR {d}/{tot}", d, tot),
                )
                self._write_json(ocr_json, pages_ocr)
                t_ocr = time.time() - t0
                total_ocr = sum(len(p["blocks"]) for p in pages_ocr)
                _emit("ocr", f"[3. OCR] {inp.name} OCR 完成: {total_ocr} 非空块 ({t_ocr:.2f}s)", 1, 1)
            else:
                pages_ocr = self._read_json(ocr_json)
                _emit("ocr", f"[3. OCR] 复用缓存 {ocr_json.name}", 1, 1)

            # Release Qwen3-VL VRAM right after OCR when translator is cloud API / ollama
            if self.cfg.translator.provider != "local_hf":
                self.unload_qwen_vl()
            self.unload_detector()

        return {
            "status": "prepared",
            "inp": inp,
            "work": work,
            "page_map": page_map,
            "pages_ocr": pages_ocr,
            "t_start": t_start,
            "t_extract": t_extract,
            "t_det": t_det,
            "t_ocr": t_ocr,
        }

    def finish_back_stages(
        self,
        prep_ctx: dict[str, Any],
        force: bool = False,
        stop_after: str | None = None,
        keep_vlm_loaded: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        gpu_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
        """Run Stage 3 (Translate) + Stage 4+5 (Render + Pack). Cloud translation runs lock-free."""
        inp: Path = prep_ctx["inp"]
        work: Path = prep_ctx["work"]
        page_map: dict[str, str] = prep_ctx["page_map"]
        pages_ocr: list[dict[str, Any]] = prep_ctx["pages_ocr"]
        trans_json = work / "03_translate.json"

        def _emit(stage: str, msg: str, current: int = 0, total: int = 0) -> None:
            print(msg, flush=True)
            if on_progress is not None:
                on_progress({"stage": stage, "message": msg, "current": current, "total": total, "issue": inp.name})

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("任务已被用户安全中止")

        # Stage 3: Translation (NO gpu_lock when provider is cloud openai_compatible / ollama!)
        _check_cancel()
        t0 = time.time()
        if force or not trans_json.exists():
            local_gl = load_glossary(self.cfg.paths.glossary_path)
            issue_gl: dict[str, str] = {}
            base_gl_path = Path(self.cfg.paths.glossary_path).resolve()
            for cand in (inp.parent / "glossary.json", work / "glossary.json"):
                if cand.exists() and cand.resolve() != base_gl_path:
                    issue_gl.update(load_glossary(cand))
            marvel_dir = (
                self.cfg.paths.marvel_glossary_dir
                if getattr(self.cfg.paths, "marvel_glossary_enabled", True)
                else None
            )
            resolver = GlossaryResolver(
                local_glossary=local_gl,
                extra_local_glossary=issue_gl,
                marvel_glossary_dir=marvel_dir,
                min_priority=self.cfg.translator.glossary_min_priority,
                max_terms=self.cfg.translator.glossary_max_terms,
                include_ambiguous=self.cfg.translator.glossary_include_ambiguous,
            )
            _emit("translate", f"[4. 翻译] {inp.name} 翻译启动 ({self.cfg.translator.provider})...", 0, 1)
            if self.cfg.translator.provider == "local_hf":
                lock_ctx = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
                with lock_ctx:
                    qwen_for_tl = self.get_qwen_vl()
                    pages_trans = translate_pages(
                        pages_ocr=pages_ocr,
                        glossary=resolver,
                        cfg=self.cfg.translator,
                        qwen_vl=qwen_for_tl,
                        glossary_report_path=work / "03_glossary_matched.json",
                    )
                    if not keep_vlm_loaded:
                        self.unload_qwen_vl()
            else:
                pages_trans = translate_pages(
                    pages_ocr=pages_ocr,
                    glossary=resolver,
                    cfg=self.cfg.translator,
                    qwen_vl=None,
                    glossary_report_path=work / "03_glossary_matched.json",
                )
            self._write_json(trans_json, pages_trans)
            t_tl = time.time() - t0
            _emit("translate", f"[4. 翻译] {inp.name} 翻译完成 ({t_tl:.2f}s)", 1, 1)
        else:
            pages_trans = self._read_json(trans_json)
            t_tl = 0.0
            _emit("translate", f"[4. 翻译] 复用缓存 {trans_json.name}", 1, 1)

        if stop_after == "translate":
            return {"status": "stopped_after_translate", "work_dir": str(work)}

        render_info = self.render_from_work_dir(
            work,
            page_map=page_map,
            pages_trans=pages_trans,
            on_progress=on_progress,
            cancel_event=cancel_event,
            gpu_lock=gpu_lock,
        )
        total_time = time.time() - prep_ctx["t_start"]
        _emit("done", f"[Done] 完成 {inp.name}: {total_time:.1f}s -> {work}", 1, 1)
        return {
            "status": "ok",
            "work_dir": str(work),
            "timings": {
                "extract_s": round(prep_ctx["t_extract"], 2),
                "detect_s": round(prep_ctx["t_det"], 2),
                "ocr_s": round(prep_ctx["t_ocr"], 2),
                "translate_s": round(t_tl, 2),
                "render_s": render_info["render_s"],
                "total_s": round(total_time, 2),
            },
            **render_info,
        }

    def translate_issue(
        self,
        input_path: str | Path,
        out_dir: str | Path,
        force: bool = False,
        stop_after: str | None = None,
        keep_vlm_loaded: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        gpu_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
        prep = self.prepare_front_stages(
            input_path=input_path,
            out_dir=out_dir,
            force=force,
            stop_after=stop_after,
            on_progress=on_progress,
            cancel_event=cancel_event,
            gpu_lock=gpu_lock,
        )
        if prep.get("status") != "prepared":
            return prep
        if stop_after == "ocr":
            return {"status": "stopped_after_ocr", "work_dir": str(prep["work"])}
        return self.finish_back_stages(
            prep_ctx=prep,
            force=force,
            stop_after=stop_after,
            keep_vlm_loaded=keep_vlm_loaded,
            on_progress=on_progress,
            cancel_event=cancel_event,
            gpu_lock=gpu_lock,
        )

    def _render_single_page_gpu(
        self,
        idx: int,
        p_data: dict[str, Any],
        src_path: Path,
        out_img_path: Path,
        qa_dir: Path,
        page_fills: list[Any],
        active_blocks: list[dict[str, Any]],
        inpainter: ComicInpainter,
        mask_fn,
        verify: bool,
        save_crops: bool,
    ) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], bytes | None]:
        tag = p_data["page"]
        preserve_icc = bool(getattr(self.cfg.output, "preserve_icc", True))
        with Image.open(src_path) as src_im:
            icc_profile = src_im.info.get("icc_profile") if preserve_icc else None
            arr = np.array(src_im.convert("RGB"))
        H, W = arr.shape[:2]
        mask_path = p_data.get("mask_file")
        page_ctd_mask = None
        if mask_path and Path(mask_path).exists():
            page_ctd_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        orig = arr.copy() if (active_blocks or page_fills) else None
        for item in page_fills:
            fx0, fy0, fx1, fy1, col = item
            ax0, ay0 = max(0, int(fx0)), max(0, int(fy0))
            ax1, ay1 = min(W, int(fx1)), min(H, int(fy1))
            if ax1 > ax0 and ay1 > ay0:
                arr[ay0:ay1, ax0:ax1] = np.array(col, dtype=np.uint8)

        page_warnings: list[dict[str, Any]] = []
        page_repairs: list[dict[str, Any]] = []
        if active_blocks:
            all_tboxes = [b["text_box"] for b in active_blocks]
            blocks_meta = []
            for blk in active_blocks:
                meta = inpainter.inpaint_block(
                    arr,
                    blk,
                    page_ctd_mask=page_ctd_mask,
                    other_text_boxes=all_tboxes,
                )
                blocks_meta.append((blk, meta))

            if verify:
                v_res = inpainter.verify_and_repair(orig, arr, blocks_meta, mask_fn, page_ctd_mask) or []
                for w in v_res:
                    w["page"] = tag
                    (page_repairs if w.get("severity") == "info" else page_warnings).append(w)

            styles = None
            if getattr(self.cfg.typesetter, "style_fidelity", True) and orig is not None:
                rot_max = float(getattr(self.cfg.typesetter, "rotation_max_deg", 25.0))
                styles = {
                    blk["id"]: estimate_block_style(orig, blk, page_ctd_mask=page_ctd_mask, meta=meta, rotation_max_deg=rot_max)
                    for blk, meta in blocks_meta
                }
            arr, ts_warns = typeset_page(
                arr,
                blocks_meta,
                self.cfg.typesetter,
                font_bold_path=self.cfg.paths.font_bold,
                styles=styles,
            )
            for w in ts_warns:
                w["page"] = tag
                page_warnings.append(w)

            if save_crops and orig is not None:
                saved_warn_ids: set[str] = set()
                for w in page_warnings:
                    wid = w["id"]
                    tbox = w.get("text_box")
                    if not tbox:
                        continue
                    if wid not in saved_warn_ids:
                        _save_qa_crop_fn(orig, arr, tbox, qa_dir / f"{wid}.jpg")
                        saved_warn_ids.add(wid)
                    w["qa_crop"] = f"qa/{wid}.jpg"
                for r in page_repairs:
                    rid = r["id"]
                    tbox = r.get("text_box")
                    if not tbox:
                        continue
                    _save_qa_crop_fn(orig, arr, tbox, qa_dir / f"repaired_{rid}.jpg")
                    r["qa_crop"] = f"qa/repaired_{rid}.jpg"

        if idx == 0 and self.cfg.output.cover_credit_enabled and self.cfg.output.cover_credit_text.strip():
            arr = draw_cover_credit(
                arr,
                text=self.cfg.output.cover_credit_text.strip(),
                font_path=self.cfg.paths.font_bold,
                corner=self.cfg.output.cover_credit_corner,
            )
        return arr, page_warnings, page_repairs, icc_profile

    def render_from_work_dir(
        self,
        work_dir: str | Path,
        page_map: dict[str, str] | None = None,
        pages_trans: list[dict[str, Any]] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        gpu_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        work = Path(work_dir)
        src_dir = work / "src"
        out_pages_dir = work / "pages"
        out_pages_dir.mkdir(parents=True, exist_ok=True)
        trans_json = work / "03_translate.json"
        qa_json = work / "qa_report.json"

        def _emit(stage: str, msg: str, current: int = 0, total: int = 0) -> None:
            print(msg, flush=True)
            if on_progress is not None:
                on_progress({"stage": stage, "message": msg, "current": current, "total": total, "issue": work.name})

        if pages_trans is None:
            pages_trans = self._read_json(trans_json)
        if page_map is None:
            page_files = extract_archive(
                src_dir,
                src_dir,
                sevenzip_exe=self.cfg.archive.sevenzip_exe,
                ignore_patterns=self.cfg.archive.ignore_patterns,
            )
            page_map = {f"p{idx:03d}": str(p) for idx, p in enumerate(page_files)}

        overrides = self._load_overrides(work)
        fills_map = overrides.get("fills") or {}
        extra_map = overrides.get("extra") or {}
        blocks_patch_map = overrides.get("blocks") or {}
        save_crops = bool(self.cfg.typesetter.qa_save_crops)
        qa_dir = work / "qa"
        if save_crops:
            qa_dir.mkdir(parents=True, exist_ok=True)
            for old_jpg in qa_dir.glob("*.jpg"):
                old_jpg.unlink()

        n_pages = len(pages_trans)
        jq = self.cfg.output.jpeg_quality
        image_format = str(getattr(self.cfg.output, "image_format", "jpg") or "jpg").lower()
        out_ext = "jpg" if image_format not in ("jpg", "png", "webp") else image_format
        preserve_icc = bool(getattr(self.cfg.output, "preserve_icc", True))
        output_scale = int(getattr(self.cfg.output, "output_scale", 100))
        verify = bool(self.cfg.inpainter.verify_residual)
        render_workers = max(1, int(getattr(self.cfg.output, "render_workers", 4)))
        use_parallel = render_workers > 1 and n_pages >= 16

        prepared: list[tuple[int, dict[str, Any], Path, Path, list[Any], list[dict[str, Any]]]] = []
        for idx, p_data in enumerate(pages_trans):
            tag = p_data["page"]
            src_path = Path(page_map[tag])
            out_img_path = out_pages_dir / f"page_{idx:03d}.{out_ext}"
            page_fills, active_blocks = _prepare_active_blocks(p_data, fills_map, extra_map, blocks_patch_map)
            prepared.append((idx, p_data, src_path, out_img_path, page_fills, active_blocks))

        all_warnings: list[dict[str, Any]] = []
        all_repairs: list[dict[str, Any]] = []
        cpu_done_cnt = 0
        gpu_done_cnt = 0
        completed_cnt = 0

        def _save_jpeg(arr_out: np.ndarray, dest: Path, icc_profile: bytes | None = None) -> None:
            _save_page_image(
                arr_out,
                dest,
                image_format=out_ext,
                jpeg_quality=jq,
                scale_pct=output_scale,
                icc_profile=icc_profile,
            )

        cover_credit_payload = (
            {
                "text": self.cfg.output.cover_credit_text.strip(),
                "corner": self.cfg.output.cover_credit_corner,
            }
            if self.cfg.output.cover_credit_enabled and self.cfg.output.cover_credit_text.strip()
            else None
        )

        if use_parallel:
            _emit("render", f"[5. 渲染] 启用 {render_workers} 进程 CPU+GPU 实时协同并行渲染 ({n_pages} 页)...", 0, n_pages)
            inp_cfg_dict = self.cfg.inpainter.model_dump()
            ts_cfg_dict = self.cfg.typesetter.model_dump()
            gpu_queue: queue.Queue[int | None] = queue.Queue()
            gpu_warnings: list[dict[str, Any]] = []
            gpu_repairs: list[dict[str, Any]] = []
            gpu_err: list[BaseException] = []
            state_lock = threading.Lock()
            gpu_queued_cnt = 0

            def _gpu_consumer() -> None:
                nonlocal gpu_done_cnt, completed_cnt
                first = gpu_queue.get()
                if first is None:
                    return
                lock_ctx = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
                try:
                    with lock_ctx, concurrent.futures.ThreadPoolExecutor(max_workers=3) as io_pool:
                        inpainter = self.get_inpainter()
                        mask_fn = self.get_detector().predict_mask if verify else None
                        save_futs: list[concurrent.futures.Future] = []
                        g_idx: int | None = first
                        while g_idx is not None:
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            idx, p_data, src_path, out_img_path, page_fills, active_blocks = prepared[g_idx]
                            arr, pw, pr, icc_p = self._render_single_page_gpu(
                                idx, p_data, src_path, out_img_path, qa_dir,
                                page_fills, active_blocks, inpainter, mask_fn, verify, save_crops,
                            )
                            gpu_warnings.extend(pw)
                            gpu_repairs.extend(pr)
                            save_futs.append(io_pool.submit(_save_jpeg, arr, out_img_path, icc_p))
                            if len(save_futs) > 12:
                                save_futs.pop(0).result()
                            with state_lock:
                                gpu_done_cnt += 1
                                completed_cnt += 1
                                cc = completed_cnt
                                cd = cpu_done_cnt
                                gd = gpu_done_cnt
                            if cc % 20 == 0 or cc == n_pages:
                                _emit("render", f"[5. 渲染] 协同渲染 {cc}/{n_pages} (CPU={cd}, GPU={gd})", cc, n_pages)
                            g_idx = gpu_queue.get()
                        for sf in save_futs:
                            sf.result()
                        if gpu_lock is not None:
                            self.unload_detector()
                            self.unload_inpainter()
                except BaseException as exc:
                    gpu_err.append(exc)

            gpu_thread = threading.Thread(target=_gpu_consumer, name="gpu-render-consumer", daemon=True)
            gpu_thread.start()
            cancelled = False
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=render_workers) as cpu_pool:
                    fut_map: dict[concurrent.futures.Future, int] = {}
                    for idx, p_data, src_path, out_img_path, page_fills, active_blocks in prepared:
                        job = {
                            "idx": idx,
                            "tag": p_data["page"],
                            "src_path": str(src_path),
                            "out_img_path": str(out_img_path),
                            "qa_dir": str(qa_dir),
                            "mask_path": p_data.get("mask_file"),
                            "page_fills": page_fills,
                            "active_blocks": active_blocks,
                            "inpainter_cfg": inp_cfg_dict,
                            "typesetter_cfg": ts_cfg_dict,
                            "font_bold": self.cfg.paths.font_bold,
                            "jpeg_quality": jq,
                            "image_format": out_ext,
                            "preserve_icc": preserve_icc,
                            "output_scale": output_scale,
                            "save_crops": save_crops,
                            "verify": verify,
                            "cover_credit": cover_credit_payload if idx == 0 else None,
                        }
                        fut = cpu_pool.submit(_cpu_render_worker, job)
                        fut_map[fut] = idx

                    for fut in concurrent.futures.as_completed(fut_map):
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            for rem in fut_map:
                                rem.cancel()
                            break
                        if gpu_err:
                            for rem in fut_map:
                                rem.cancel()
                            break
                        res = fut.result()
                        if res["status"] == "done":
                            all_warnings.extend(res["warnings"])
                            all_repairs.extend(res["repairs"])
                            with state_lock:
                                cpu_done_cnt += 1
                                completed_cnt += 1
                                cc = completed_cnt
                                cd = cpu_done_cnt
                                gd = gpu_done_cnt
                            if cc % 20 == 0 or cc == n_pages:
                                _emit("render", f"[5. 渲染] 协同渲染 {cc}/{n_pages} (CPU={cd}, GPU={gd}, 队列={max(0, gpu_queued_cnt - gd)})", cc, n_pages)
                        else:
                            gpu_queued_cnt += 1
                            gpu_queue.put(int(res["idx"]))
            finally:
                gpu_queue.put(None)
                gpu_thread.join()

            if cancelled:
                raise InterruptedError("任务已被用户安全中止")
            if gpu_err:
                raise gpu_err[0]
            all_warnings.extend(gpu_warnings)
            all_repairs.extend(gpu_repairs)
            all_warnings.sort(key=lambda x: (x.get("page", ""), x.get("id", "")))
            all_repairs.sort(key=lambda x: (x.get("page", ""), x.get("id", "")))
        else:
            lock_ctx = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
            with lock_ctx, concurrent.futures.ThreadPoolExecutor(max_workers=3) as io_pool:
                inpainter = self.get_inpainter()
                mask_fn = self.get_detector().predict_mask if verify else None
                save_futs: list[concurrent.futures.Future] = []
                for idx, p_data, src_path, out_img_path, page_fills, active_blocks in prepared:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("任务已被用户安全中止")
                    arr, pw, pr, icc_p = self._render_single_page_gpu(
                        idx, p_data, src_path, out_img_path, qa_dir,
                        page_fills, active_blocks, inpainter, mask_fn, verify, save_crops,
                    )
                    all_warnings.extend(pw)
                    all_repairs.extend(pr)
                    save_futs.append(io_pool.submit(_save_jpeg, arr, out_img_path, icc_p))
                    if len(save_futs) > 12:
                        save_futs.pop(0).result()
                    gpu_done_cnt += 1
                    completed_cnt += 1
                    if completed_cnt % 20 == 0 or completed_cnt == n_pages:
                        _emit("render", f"[5. 渲染] 渲染排版 {completed_cnt}/{n_pages}", completed_cnt, n_pages)
                for sf in save_futs:
                    sf.result()
                if gpu_lock is not None:
                    self.unload_detector()
                    self.unload_inpainter()

        rendered_paths = [item[3] for item in prepared]
        self._write_json(
            qa_json,
            {
                "pages": len(rendered_paths),
                "warnings_count": len(all_warnings),
                "warnings": all_warnings,
                "repairs_count": len(all_repairs),
                "repairs": all_repairs,
                "cpu_pages": cpu_done_cnt,
                "gpu_pages": gpu_done_cnt,
            },
        )

        # Stage 5: Packaging (pure CPU/disk, NO gpu_lock held!)
        _emit("pack", f"[5. 打包] {work.name} 正在打包导出 CBZ/PDF/EPUB...", 0, 1)
        stem = self._output_stem(work)
        out_files: dict[str, str] = {}
        if self.cfg.output.export_cbz:
            cbz_path = export_cbz(rendered_paths, work / f"{stem}.cbz")
            out_files["cbz"] = str(cbz_path)
        if self.cfg.output.export_pdf:
            pdf_path = export_pdf(rendered_paths, work / f"{stem}.pdf")
            out_files["pdf"] = str(pdf_path)
        if getattr(self.cfg.output, "export_epub", False):
            epub_path = export_epub(rendered_paths, work / f"{stem}.epub", title=stem)
            out_files["epub"] = str(epub_path)

        t_render = round(time.time() - t0, 2)
        self._write_json(work / "done.json", {"outputs": out_files, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        _emit(
            "pack",
            f"[5. 渲染打包] 已完成 {len(rendered_paths)} 页 ({t_render:.2f}s, CPU={cpu_done_cnt}/GPU={gpu_done_cnt})，QA 警告: {len(all_warnings)}，自动修复: {len(all_repairs)}",
            1,
            1,
        )
        return {
            "render_s": t_render,
            "pages_count": len(rendered_paths),
            "cpu_pages": cpu_done_cnt,
            "gpu_pages": gpu_done_cnt,
            "qa_warnings": len(all_warnings),
            "outputs": out_files,
        }

    @staticmethod
    def _output_stem(work: Path) -> str:
        """'<original issue name> [中文汉化]', falling back to the work dir name."""
        name = work.name
        meta_path = work / "issue_meta.json"
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    name = json.load(f).get("name") or name
            except (OSError, ValueError):
                pass
        for ch in '<>:"/\\|?*':
            name = name.replace(ch, "_")
        return name if "汉化" in name else f"{name} [中文汉化]"

    def batch_translate(
        self,
        root_path: str | Path,
        out_root: str | Path,
        force: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        out_base = Path(out_root)
        scratch_dir = out_base / "_extracted_batch"
        issues = discover_batch_inputs(
            root_path,
            scratch_extract_dir=scratch_dir,
            sevenzip_exe=self.cfg.archive.sevenzip_exe,
        )
        print(f"[Batch] Discovered {len(issues)} archive(s) under {root_path}", flush=True)
        todo: list[tuple[int, Path, Path]] = []
        results: list[dict[str, Any]] = []
        for idx, issue_path in enumerate(issues, 1):
            issue_work = out_base / issue_path.stem
            done_marker = issue_work / "done.json"
            if not force and done_marker.exists():
                print(f"[Batch {idx}/{len(issues)}] Skipping already done: {issue_path.name}", flush=True)
                results.append({"status": "skipped", "issue": str(issue_path), "work_dir": str(issue_work)})
                continue
            todo.append((idx, issue_path, issue_work))

        use_overlap = (
            bool(getattr(self.cfg, "pipeline_overlap", True))
            and self.cfg.translator.provider == "openai_compatible"
            and len(todo) >= 2
        )
        if not use_overlap:
            for idx, issue_path, issue_work in todo:
                if cancel_event is not None and cancel_event.is_set():
                    break
                print(f"\n[Batch {idx}/{len(issues)}] Processing: {issue_path.name}", flush=True)
                res = self.translate_issue(
                    issue_path, issue_work, force=force,
                    on_progress=on_progress, cancel_event=cancel_event,
                )
                results.append(res)
            return results

        print(f"[Batch] Cross-book pipeline overlap ENABLED for {len(todo)} book(s) (gpu_lock active)", flush=True)
        gpu_lock = threading.Lock()
        pending_tail: concurrent.futures.Future | None = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as tail_pool:
            for idx, issue_path, issue_work in todo:
                if cancel_event is not None and cancel_event.is_set():
                    break
                print(f"\n[Batch {idx}/{len(issues)}] Front stages (Extract+Detect+OCR): {issue_path.name}", flush=True)
                prep = self.prepare_front_stages(
                    issue_path, issue_work, force=force,
                    on_progress=on_progress, cancel_event=cancel_event, gpu_lock=gpu_lock,
                )
                # Wait for previous book's tail before submitting next tail (at most 1 in flight)
                if pending_tail is not None:
                    results.append(pending_tail.result())
                    pending_tail = None
                if prep.get("status") != "prepared":
                    results.append(prep)
                    continue
                pending_tail = tail_pool.submit(
                    self.finish_back_stages,
                    prep,
                    force=force,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                    gpu_lock=gpu_lock,
                )
            if pending_tail is not None:
                results.append(pending_tail.result())
        return results
