from __future__ import annotations

import copy
import ctypes
import os
import sys
from pathlib import Path
from typing import Any

from comic_tl.config import (
    DEFAULT_CONFIG_PATH,
    AppConfig,
    load_raw_config_dict,
    resolve_app_path,
    save_config_dict,
)


def get_system_ram_gb() -> float:
    """Return total physical system RAM in GB using stdlib only."""
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def _resolve_model_ready(cfg_dict: dict[str, Any]) -> dict[str, bool]:
    ctd_raw = cfg_dict.get("detector", {}).get("onnx_path", "./models/comictextdetector.pt.onnx")
    lama_raw = cfg_dict.get("inpainter", {}).get("lama_model_path", "./models/big-lama.pt")
    qwen_raw = cfg_dict.get("ocr", {}).get("qwen_model_id", "./models/Qwen3-VL-4B-Instruct")

    ctd_path = Path(resolve_app_path(ctd_raw))
    lama_path = Path(resolve_app_path(lama_raw))
    qwen_dir = Path(resolve_app_path(qwen_raw))

    return {
        "ctd": ctd_path.exists() and ctd_path.stat().st_size > 1_000_000,
        "lama": lama_path.exists() and lama_path.stat().st_size > 50_000_000,
        "qwen_vl": qwen_dir.exists() and any(qwen_dir.glob("*.safetensors")),
    }


def detect_hardware(cfg_or_dict: AppConfig | dict[str, Any] | None = None) -> dict[str, Any]:
    """Probe local GPU, VRAM, CPU cores, RAM, ONNXRuntime providers, and model readiness."""
    if isinstance(cfg_or_dict, AppConfig):
        cfg_dict = cfg_or_dict.model_dump()
    elif isinstance(cfg_or_dict, dict):
        cfg_dict = cfg_or_dict
    else:
        cfg_dict = load_raw_config_dict(DEFAULT_CONFIG_PATH)

    gpu_name = "CPU 模式"
    vram_gb = 0.0
    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = str(torch.cuda.get_device_name(0))
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    except Exception:
        pass

    ort_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except Exception:
        pass

    cpu_cores = max(1, int(os.cpu_count() or 1))
    ram_gb = get_system_ram_gb()
    models_ready = _resolve_model_ready(cfg_dict)
    fingerprint = f"{gpu_name}|{vram_gb:.1f}|{cpu_cores}"

    return {
        "cuda_ok": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "ort_cuda": "CUDAExecutionProvider" in ort_providers,
        "ort_providers": ort_providers,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "models_ready": models_ready,
        "fingerprint": fingerprint,
    }


def recommend_profile(hw: dict[str, Any]) -> dict[str, Any]:
    """Map detected hardware capabilities to safe, optimal pipeline settings."""
    cuda_ok = bool(hw.get("cuda_ok", False))
    vram_gb = float(hw.get("vram_gb", 0.0) or 0.0)
    cpu_cores = max(1, int(hw.get("cpu_cores", 1) or 1))
    ram_gb = float(hw.get("ram_gb", 0.0) or 0.0)
    qwen_ready = bool((hw.get("models_ready") or {}).get("qwen_vl", False))

    if cuda_ok and vram_gb >= 14.5:
        tier = "flagship"
        label = "旗舰独显"
        device = "cuda"
        ocr_engine = "qwen_vl" if qwen_ready else "rapidocr"
        batch_size = 16
        use_lama = True
        pipeline_overlap = True
        if cpu_cores >= 8 and ram_gb >= 20:
            render_workers = 4
        elif cpu_cores >= 4 and ram_gb >= 12:
            render_workers = 2
        else:
            render_workers = 1
        reason = f"检测到 {vram_gb:.1f} GB 大显存，启用 Qwen3-VL 高精度满速批处理、LaMa 补图与跨书流水线重叠。"
        if not qwen_ready:
            reason = f"检测到 {vram_gb:.1f} GB 大显存，但未检测到本地 Qwen3-VL 模型，暂自动切换为 RapidOCR 防报错（下载模型后可切回 Qwen3-VL）。"
    elif cuda_ok and vram_gb >= 9.5:
        tier = "mainstream"
        label = "主流独显"
        device = "cuda"
        ocr_engine = "qwen_vl" if qwen_ready else "rapidocr"
        batch_size = 6
        use_lama = True
        pipeline_overlap = True
        if cpu_cores >= 8 and ram_gb >= 16:
            render_workers = 4
        elif cpu_cores >= 4 and ram_gb >= 12:
            render_workers = 2
        else:
            render_workers = 1
        reason = f"检测到 {vram_gb:.1f} GB 显存，启用 Qwen3-VL（保守 batch_size=6 防爆显存）、LaMa 补图与跨书流水线重叠。"
        if not qwen_ready:
            reason = f"检测到 {vram_gb:.1f} GB 显存，但未检测到本地 Qwen3-VL 模型，暂自动切换为 RapidOCR 防报错。"
    elif cuda_ok and vram_gb >= 5.5:
        tier = "entry_gpu"
        label = "轻显存独显"
        device = "cuda"
        ocr_engine = "rapidocr"
        batch_size = 4
        use_lama = True
        pipeline_overlap = True
        render_workers = 2 if (cpu_cores >= 4 and ram_gb >= 12) else 1
        reason = f"检测到 {vram_gb:.1f} GB 显存（运行 8.5 GB Qwen3-VL 易溢出），自动切换为轻量 RapidOCR + LaMa GPU 补图。"
    else:
        tier = "cpu_or_low_vram"
        label = "纯 CPU / 低显存"
        device = "cuda" if (cuda_ok and vram_gb >= 3.5) else "cpu"
        ocr_engine = "rapidocr"
        batch_size = 4
        use_lama = False
        pipeline_overlap = False
        render_workers = 2 if (cpu_cores >= 6 and ram_gb >= 12) else 1
        if cuda_ok:
            reason = f"显存仅 {vram_gb:.1f} GB，已自动切换为轻量 RapidOCR、关闭 LaMa（改用 OpenCV 极速补图）与跨书重叠以保证稳定。"
        else:
            reason = "未检测到可用 NVIDIA CUDA，已自动切换为纯 CPU 模式（RapidOCR + OpenCV 补图），建议配合云端 API 翻译使用。"

    return {
        "tier": tier,
        "label": label,
        "reason": reason,
        "hardware": hw,
        "recommended": {
            "device": device,
            "pipeline_overlap": pipeline_overlap,
            "ocr": {
                "engine": ocr_engine,
                "batch_size": batch_size,
            },
            "inpainter": {
                "use_lama_for_complex": use_lama,
            },
            "output": {
                "render_workers": render_workers,
            },
        },
    }


def apply_profile_to_dict(cfg_dict: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of cfg_dict with only hardware-related keys updated."""
    out = copy.deepcopy(cfg_dict)
    rec = profile["recommended"]
    out["device"] = rec["device"]
    out["pipeline_overlap"] = bool(rec["pipeline_overlap"])

    out.setdefault("ocr", {})
    out["ocr"]["engine"] = rec["ocr"]["engine"]
    out["ocr"]["batch_size"] = int(rec["ocr"]["batch_size"])

    out.setdefault("inpainter", {})
    out["inpainter"]["use_lama_for_complex"] = bool(rec["inpainter"]["use_lama_for_complex"])

    out.setdefault("output", {})
    out["output"]["render_workers"] = int(rec["output"]["render_workers"])

    hw = profile.get("hardware") or {}
    out["hardware_fingerprint"] = str(hw.get("fingerprint", ""))
    return out


def maybe_auto_adapt_config(
    config_path: str | Path | None = None,
    force: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Auto-apply recommended hardware profile on first run or hardware change (or force=True)."""
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg_dict = load_raw_config_dict(target)
    hw = detect_hardware(cfg_dict)
    profile = recommend_profile(hw)

    auto_enabled = bool(cfg_dict.get("auto_hardware_profile", True))
    prev_fp = str(cfg_dict.get("hardware_fingerprint", "") or "")
    cur_fp = str(hw.get("fingerprint", "") or "")

    should_apply = force or (auto_enabled and prev_fp != cur_fp)
    if should_apply:
        updated = apply_profile_to_dict(cfg_dict, profile)
        save_config_dict(updated, target)
        rec = profile["recommended"]
        action = "已按本机硬件一键应用" if force else "检测到新硬件环境，已自动匹配"
        print(
            f"[硬件自适应] {action}「{profile['label']}」档位: "
            f"device={rec['device']}, ocr={rec['ocr']['engine']}(bs={rec['ocr']['batch_size']}), "
            f"lama={rec['inpainter']['use_lama_for_complex']}, "
            f"render_workers={rec['output']['render_workers']}, "
            f"pipeline_overlap={rec['pipeline_overlap']}",
            flush=True,
        )
    return should_apply, profile
