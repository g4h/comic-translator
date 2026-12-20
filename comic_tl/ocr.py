from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _ensure_torch_cuda_dlls() -> None:
    try:
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib) and torch_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


class SharedQwenVL:
    """Singleton-style holder for Qwen3-VL-4B-Instruct shared across OCR and local translation.

    Optimizations:
    - Uses SDPA attention when supported for faster vision+text prefill/decode
    - Area-buckets OCR crops so each batch has minimal padding waste
    - Adapts max_new_tokens per batch to avoid unnecessary token ceiling overhead
    """

    def __init__(
        self,
        model_id: str = "./models/Qwen3-VL-4B-Instruct",
        device: str = "cuda",
    ) -> None:
        from pathlib import Path
        import warnings
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.utils import logging as hf_logging

        warnings.filterwarnings("ignore", message=".*processor_kwargs.*")
        hf_logging.set_verbosity_error()

        self.model_id = model_id
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        local_only = Path(model_id).exists()
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_only)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"

        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": "auto" if self.device == "cuda" else None,
            "local_files_only": local_only,
            "use_kernels": False,
        }
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                attn_implementation="sdpa",
                **load_kwargs,
            ).eval()
        except Exception:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                **load_kwargs,
            ).eval()

    def _apply_chat(self, messages: list[dict[str, Any]]) -> str:
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    @staticmethod
    def _build_pixel_budget_batches(
        indexed: list[tuple[int, Image.Image]],
        max_batch_size: int,
        max_batch_pixels: int = 1_800_000,
    ) -> list[list[tuple[int, Image.Image]]]:
        """Group area-sorted crops into batches capped by both count and total pixel area.

        Prevents the final bucket of giant splash/credits crops from spiking 16GB VRAM into WDDM swap.
        """
        batches: list[list[tuple[int, Image.Image]]] = []
        bs = max(1, int(max_batch_size))
        cur: list[tuple[int, Image.Image]] = []
        cur_max_area = 0
        for item in indexed:
            area = max(1, item[1].width * item[1].height)
            next_max_area = max(cur_max_area, area)
            # Estimate padded tensor budget = (next count) * (largest crop area in batch)
            if cur and (len(cur) >= bs or (len(cur) + 1) * next_max_area > max_batch_pixels):
                batches.append(cur)
                cur = [item]
                cur_max_area = area
            else:
                cur.append(item)
                cur_max_area = next_max_area
        if cur:
            batches.append(cur)
        return batches

    def _run_ocr_batch_with_oom_split(
        self,
        batch_imgs: list[Image.Image],
        msg_template: str,
        eff_tokens: int,
    ) -> list[str]:
        """Run one OCR batch, splitting recursively in half on CUDA OOM."""
        texts = [msg_template] * len(batch_imgs)
        try:
            inputs = self.processor(
                text=texts,
                images=batch_imgs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=eff_tokens,
                do_sample=False,
            )
            trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs["input_ids"], gen_ids)
            ]
            return self.processor.batch_decode(trimmed, skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            if len(batch_imgs) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(batch_imgs) // 2
            left = self._run_ocr_batch_with_oom_split(batch_imgs[:mid], msg_template, eff_tokens)
            right = self._run_ocr_batch_with_oom_split(batch_imgs[mid:], msg_template, eff_tokens)
            return left + right

    @torch.no_grad()
    def ocr_crops(
        self,
        crops: list[Image.Image],
        batch_size: int = 16,
        max_new_tokens: int = 160,
        progress_cb=None,
    ) -> list[str]:
        if not crops:
            return []
        prompt = "Transcribe all English text verbatim. Preserve punctuation. Output EMPTY if none."
        msg_template = self._apply_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
        )

        # Area bucketing: sort indices by pixel area (with aspect bucket tie-break) to slash padding waste
        indexed = list(enumerate(crops))
        indexed.sort(key=lambda item: (item[1].width * item[1].height, item[1].height))

        results = [""] * len(crops)
        batches = self._build_pixel_budget_batches(indexed, max_batch_size=batch_size)
        done = 0

        for chunk in batches:
            batch_imgs = [im for _, im in chunk]

            # Adaptive token budget based on largest crop in this bucket
            max_area = max(im.width * im.height for im in batch_imgs)
            if max_area <= 28000:
                eff_tokens = min(max_new_tokens, 64)
            elif max_area <= 85000:
                eff_tokens = min(max_new_tokens, 112)
            else:
                eff_tokens = max_new_tokens

            decoded = self._run_ocr_batch_with_oom_split(batch_imgs, msg_template, eff_tokens)
            for (orig_idx, _), d in zip(chunk, decoded):
                results[orig_idx] = self._clean_ocr_output(d)

            done += len(chunk)
            if progress_cb is not None:
                progress_cb(done, len(crops))

        return results

    @torch.no_grad()
    def generate_text(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 4096) -> str:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]
        text = self._apply_chat(msgs)
        inputs = self.processor(text=[text], return_tensors="pt").to(self.model.device)
        gen_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        out = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return out.strip()

    @staticmethod
    def _clean_ocr_output(txt: str) -> str:
        t = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
        t = re.sub(r"\s+", " ", t).strip()
        if t.upper() in {"EMPTY", "NONE", "N/A", "NO TEXT"}:
            return ""
        if not any(ch.isalnum() for ch in t):
            return ""
        return t


class RapidOcrWrapper:
    def __init__(self, use_cuda: bool = True) -> None:
        _ensure_torch_cuda_dlls()
        from rapidocr import RapidOCR

        self.engine = RapidOCR(
            params={
                "EngineConfig.onnxruntime.use_cuda": bool(use_cuda),
                "Global.use_cls": False,
                "Det.limit_side_len": 960,
            }
        )

    def ocr_pages_with_conf(
        self,
        pages_detect: list[dict[str, Any]],
        page_paths: dict[str, str],
        progress_cb=None,
    ) -> dict[str, tuple[str, float, int]]:
        """Page-level RapidOCR (1 det+rec call per page instead of per crop — 3x faster)."""
        out: dict[str, tuple[str, float, int]] = {}
        total = len(pages_detect)
        for idx, pd in enumerate(pages_detect, 1):
            blocks = pd.get("blocks", [])
            if not blocks:
                continue
            img = np.array(Image.open(page_paths[pd["page"]]).convert("RGB"))
            try:
                res = self.engine(img)
            except Exception:
                res = None
            lines: list[tuple[float, float, float, float, str, float]] = []
            if res and getattr(res, "boxes", None) is not None and getattr(res, "txts", None):
                scores = getattr(res, "scores", None) or [0.0] * len(res.txts)
                for poly, txt, sc in zip(res.boxes, res.txts, scores):
                    ts = txt.strip()
                    if not ts:
                        continue
                    xs, ys = poly[:, 0], poly[:, 1]
                    lines.append((float(xs.mean()), float(ys.mean()), float(ys.min()), float(xs.min()), ts, float(sc)))
            for blk in blocks:
                x0, y0, x1, y1 = blk["text_box"]
                matched = [ln for ln in lines if x0 - 6 <= ln[0] <= x1 + 6 and y0 - 6 <= ln[1] <= y1 + 6]
                matched.sort(key=lambda ln: (round(ln[2] / 12.0), ln[3]))
                if matched:
                    out[blk["id"]] = (
                        " ".join(m[4] for m in matched),
                        min(m[5] for m in matched),
                        len(matched),
                    )
                else:
                    out[blk["id"]] = ("", 0.0, 0)
            if progress_cb is not None and (idx % 10 == 0 or idx == total):
                progress_cb(idx, total)
        return out

    def ocr_crops_with_conf(self, crops: list[Image.Image], progress_cb=None) -> list[tuple[str, float, int]]:
        results: list[tuple[str, float, int]] = []
        total = len(crops)
        for idx, crop in enumerate(crops, 1):
            arr = np.array(crop.convert("RGB"))
            try:
                res = self.engine(arr)
            except Exception:
                res = None
            if res and getattr(res, "txts", None):
                lines = []
                scores = []
                raw_scores = getattr(res, "scores", None) or [0.0] * len(res.txts)
                for t, sc in zip(res.txts, raw_scores):
                    ts = t.strip()
                    if ts:
                        lines.append(ts)
                        scores.append(float(sc))
                results.append((" ".join(lines), min(scores), len(lines)) if lines else ("", 0.0, 0))
            else:
                results.append(("", 0.0, 0))
            if progress_cb is not None and (idx % 100 == 0 or idx == total):
                progress_cb(idx, total)
        return results

    def ocr_crops(self, crops: list[Image.Image], progress_cb=None) -> list[str]:
        return [t for t, _, _ in self.ocr_crops_with_conf(crops, progress_cb=progress_cb)]


def _is_trusted_rapidocr_line(txt: str, min_conf: float, n_lines: int, thr: float) -> bool:
    """Only accept RapidOCR directly in hybrid mode when high-confidence & clean English lettering."""
    t = txt.strip()
    if not t or min_conf < thr:
        return False
    # Reject CJK misreads or suspiciously dense paragraphs (let Qwen3-VL handle those)
    if any("\u4e00" <= ch <= "\u9fff" for ch in t):
        return False
    if n_lines > 5 or len(t) > 140:
        return False
    alpha_cnt = sum(1 for c in t if c.isascii() and c.isalpha())
    if alpha_cnt < 2:
        return False
    # Reject weird garbled punctuation ratios
    weird_cnt = sum(1 for c in t if c in "|_~`^<>[]{}@")
    if weird_cnt >= 2:
        return False
    return True


def run_ocr_on_pages(
    pages_detect: list[dict[str, Any]],
    page_paths: dict[str, str],
    engine_name: str = "qwen_vl",
    qwen_vl: SharedQwenVL | None = None,
    rapid_ocr: RapidOcrWrapper | None = None,
    qwen_model_id: str = "./models/Qwen3-VL-4B-Instruct",
    device: str = "cuda",
    batch_size: int = 16,
    max_new_tokens: int = 160,
    crop_padding_px: int = 10,
    hybrid_conf_threshold: float = 0.92,
    progress_cb=None,
) -> tuple[list[dict[str, Any]], SharedQwenVL | None]:
    """Run OCR on all detected text blocks across pages.

    Modes:
    - qwen_vl:  Highest accuracy on stylized comic lettering (area-bucketed + SDPA)
    - hybrid:   GPU RapidOCR first pass; only low-confidence/dense blocks go to Qwen3-VL (2-3x faster)
    - rapidocr: Fastest lightweight GPU RapidOCR only (no Qwen3-VL VRAM needed)
    """
    all_crops: list[Image.Image] = []
    block_refs: list[dict[str, Any]] = []

    for p_data in pages_detect:
        page_tag = p_data["page"]
        blocks = p_data.get("blocks", [])
        if not blocks:
            continue
        img = Image.open(page_paths[page_tag]).convert("RGB")
        W, H = img.size
        for blk in blocks:
            x0, y0, x1, y1 = blk["text_box"]
            cx0 = max(0, x0 - crop_padding_px)
            cy0 = max(0, y0 - crop_padding_px)
            cx1 = min(W, x1 + crop_padding_px)
            cy1 = min(H, y1 + crop_padding_px)
            crop = img.crop((cx0, cy0, cx1, cy1))
            if crop.width < 120 or crop.height < 60:
                scale = max(2, int(round(140 / max(1, min(crop.width, crop.height)))))
                scale = min(scale, 3)
                crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
            all_crops.append(crop)
            block_refs.append(blk)

    texts: list[str] = [""] * len(all_crops)

    if engine_name == "rapidocr":
        if rapid_ocr is None:
            rapid_ocr = RapidOcrWrapper()
        page_res = rapid_ocr.ocr_pages_with_conf(pages_detect, page_paths, progress_cb=progress_cb)
        for idx, blk in enumerate(block_refs):
            texts[idx] = page_res.get(blk["id"], ("", 0.0, 0))[0]
    elif engine_name == "hybrid":
        if rapid_ocr is None:
            rapid_ocr = RapidOcrWrapper()
        page_res = rapid_ocr.ocr_pages_with_conf(pages_detect, page_paths)
        fallback_indices: list[int] = []
        fallback_crops: list[Image.Image] = []
        for idx, blk in enumerate(block_refs):
            txt, conf, n_lines = page_res.get(blk["id"], ("", 0.0, 0))
            if _is_trusted_rapidocr_line(txt, conf, n_lines, hybrid_conf_threshold):
                texts[idx] = txt
            else:
                fallback_indices.append(idx)
                fallback_crops.append(all_crops[idx])
        kept_fast = len(all_crops) - len(fallback_indices)
        print(
            f"  [Hybrid OCR] RapidOCR accepted {kept_fast}/{len(all_crops)} "
            f"({kept_fast * 100.0 / max(1, len(all_crops)):.1f}%), sending {len(fallback_crops)} to Qwen3-VL",
            flush=True,
        )
        # Release RapidOCR VRAM before loading Qwen3-VL
        del rapid_ocr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if fallback_crops:
            if qwen_vl is None:
                qwen_vl = SharedQwenVL(model_id=qwen_model_id, device=device)
            qwen_texts = qwen_vl.ocr_crops(
                fallback_crops,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                progress_cb=progress_cb,
            )
            for idx, qtxt in zip(fallback_indices, qwen_texts):
                texts[idx] = qtxt
    else:  # qwen_vl
        if qwen_vl is None:
            qwen_vl = SharedQwenVL(model_id=qwen_model_id, device=device)
        texts = qwen_vl.ocr_crops(
            all_crops,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            progress_cb=progress_cb,
        )

    for blk, txt in zip(block_refs, texts):
        blk["en"] = txt

    cleaned_pages: list[dict[str, Any]] = []
    for p_data in pages_detect:
        kept_blocks = [b for b in p_data.get("blocks", []) if b.get("en", "").strip()]
        cleaned_pages.append({**p_data, "blocks": kept_blocks})

    return cleaned_pages, qwen_vl
