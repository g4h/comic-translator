from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Ensure PyTorch CUDA 12 / cuDNN 9 DLLs are discoverable by onnxruntime-gpu on Windows
try:
    import torch

    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(_torch_lib) and _torch_lib not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from comic_tl.archive import (
    ARCHIVE_EXTS,
    IMAGE_EXTS,
    is_translated_output_archive,
    is_work_output_dir,
    natural_key,
    scan_source_archives,
)
from comic_tl.config import (
    DEFAULT_CONFIG_PATH,
    load_config,
    load_raw_config_dict,
    resolve_app_path,
    save_config_dict,
)
from comic_tl.hardware import detect_hardware, maybe_auto_adapt_config, recommend_profile
from comic_tl.pipeline import ComicPipeline

app = FastAPI(title="漫画 AI 自动汉化工具", version="2.0.0")
UI_STATE_PATH = APP_ROOT / ".ui_state.json"
_UI_STATE_KEYS = {
    "input_paths",
    "output_root",
    "task_mode",
    "opt_resume",
    "opt_sort_size",
    "opt_force",
    "preview_dir",
    "preview_mode",
    "active_tab",
}


def _load_ui_state() -> dict[str, Any]:
    if not UI_STATE_PATH.exists():
        return {}
    try:
        data = json.loads(UI_STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_ui_state(patch: dict[str, Any]) -> dict[str, Any]:
    cur = _load_ui_state()
    for k, v in (patch or {}).items():
        if k in _UI_STATE_KEYS:
            cur[k] = v
    try:
        UI_STATE_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return cur


def clean_out_name(stem: str) -> str:
    s = re.sub(r"\([^)]*\)", "", stem)
    s = re.sub(r"GetComics\.INFO", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" -_")
    s = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", s).strip("_")
    return f"{s or stem}_CN"


class TaskManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.running = False
        self.mode = "translate"
        self.started_at = 0.0
        self.finished_at = 0.0
        self.queue: list[dict[str, Any]] = []
        self.current_index = -1
        self.current_issue = ""
        self.current_stage = "idle"
        self.stage_current = 0
        self.stage_total = 0
        self.last_error = ""
        self.logs: collections.deque[dict[str, Any]] = collections.deque(maxlen=600)
        self.log_seq = 0

    def add_log(self, text: str, level: str = "info") -> None:
        with self.lock:
            self.log_seq += 1
            self.logs.append({
                "seq": self.log_seq,
                "ts": time.strftime("%H:%M:%S"),
                "level": level,
                "text": str(text),
            })

    def status(self, since_seq: int = 0) -> dict[str, Any]:
        with self.lock:
            elapsed = (
                (time.time() - self.started_at)
                if self.running and self.started_at
                else ((self.finished_at - self.started_at) if self.finished_at and self.started_at else 0.0)
            )
            done_cnt = sum(1 for it in self.queue if it["status"] in ("done", "skipped"))
            fail_cnt = sum(1 for it in self.queue if it["status"] == "error")
            pct = 0.0
            if self.stage_total > 0:
                pct = min(100.0, round(self.stage_current * 100.0 / self.stage_total, 1))
            new_logs = [ln for ln in self.logs if ln["seq"] > since_seq]
            return {
                "running": self.running,
                "mode": self.mode,
                "elapsed_s": round(elapsed, 1),
                "current_index": self.current_index,
                "current_issue": self.current_issue,
                "current_stage": self.current_stage,
                "stage_current": self.stage_current,
                "stage_total": self.stage_total,
                "stage_pct": pct,
                "done_count": done_cnt,
                "error_count": fail_cnt,
                "total_count": len(self.queue),
                "last_error": self.last_error,
                "queue": list(self.queue),
                "logs": new_logs,
                "log_seq": self.log_seq,
            }

    def stop(self) -> bool:
        with self.lock:
            if not self.running:
                return False
            self.cancel_event.set()
        self.add_log("收到停止请求，将在当前安全检查点中止并保留已完成的缓存…", "warn")
        return True

    def start(
        self,
        paths: list[str],
        output_root: str,
        mode: str = "translate",
        resume: bool = True,
        force: bool = False,
        sort_by_size: bool = True,
    ) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("当前已有任务正在运行，请先等待完成或点击安全停止。")

            if mode == "translate":
                cfg_chk = load_config(DEFAULT_CONFIG_PATH)
                if cfg_chk.translator.provider == "openai_compatible" and not cfg_chk.translator.resolve_api_key():
                    raise ValueError(
                        "当前为云端 API 翻译模式，但未检测到 API Key。请先在「参数配置」填写 API Key 并保存，或切换为「纯本地 Qwen3-VL / Ollama」模式。"
                    )

            expanded: list[dict[str, Any]] = []
            seen: set[str] = set()
            filtered_output_cnt = 0
            skipped_done_cnt = 0

            def _is_already_done(out_base: Path, stem: str, resolved_out_dir: Path) -> bool:
                return (resolved_out_dir / "done.json").exists() or (out_base / stem / "done.json").exists()

            for raw_p in paths:
                p = Path(raw_p)
                if not p.exists():
                    continue
                if mode == "render":
                    if p.is_dir() and (p / "03_translate.json").exists():
                        key = str(p.resolve())
                        if key not in seen:
                            seen.add(key)
                            expanded.append({"path": key, "name": p.name, "size_mb": 0.0, "status": "pending", "out_dir": key, "note": ""})
                    elif p.is_dir():
                        for sub in sorted(p.iterdir()):
                            if sub.is_dir() and (sub / "03_translate.json").exists():
                                key = str(sub.resolve())
                                if key not in seen:
                                    seen.add(key)
                                    expanded.append({"path": key, "name": sub.name, "size_mb": 0.0, "status": "pending", "out_dir": key, "note": ""})
                else:
                    if p.is_file() and p.suffix.lower() in ARCHIVE_EXTS:
                        if is_translated_output_archive(p) and not force:
                            filtered_output_cnt += 1
                            continue
                        key = str(p.resolve())
                        if key not in seen:
                            seen.add(key)
                            out_base = Path(output_root) if output_root else p.parent
                            out_dir = (out_base / clean_out_name(p.stem)).resolve()
                            if resume and not force and _is_already_done(out_base, p.stem, out_dir):
                                skipped_done_cnt += 1
                                continue
                            expanded.append({
                                "path": key,
                                "name": p.name,
                                "size_mb": round(p.stat().st_size / 1048576.0, 1),
                                "status": "pending",
                                "out_dir": str(out_dir),
                                "note": "",
                            })
                    elif p.is_dir():
                        if is_work_output_dir(p):
                            filtered_output_cnt += 1
                            continue
                        found_arch, f_cnt = scan_source_archives(p)
                        filtered_output_cnt += f_cnt
                        if found_arch:
                            for f in found_arch:
                                key = str(f.resolve())
                                if key not in seen:
                                    seen.add(key)
                                    out_base = Path(output_root) if output_root else f.parent
                                    out_dir = (out_base / clean_out_name(f.stem)).resolve()
                                    if resume and not force and _is_already_done(out_base, f.stem, out_dir):
                                        skipped_done_cnt += 1
                                        continue
                                    expanded.append({
                                        "path": key,
                                        "name": f.name,
                                        "size_mb": round(f.stat().st_size / 1048576.0, 1),
                                        "status": "pending",
                                        "out_dir": str(out_dir),
                                        "note": "",
                                    })
                        else:
                            # Treat folder itself as an image-folder comic
                            imgs = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
                            if imgs:
                                key = str(p.resolve())
                                if key not in seen:
                                    seen.add(key)
                                    out_base = Path(output_root) if output_root else p.parent
                                    out_dir = (out_base / clean_out_name(p.name)).resolve()
                                    if resume and not force and _is_already_done(out_base, p.name, out_dir):
                                        skipped_done_cnt += 1
                                        continue
                                    expanded.append({
                                        "path": key,
                                        "name": p.name,
                                        "size_mb": round(sum(f.stat().st_size for f in imgs) / 1048576.0, 1),
                                        "status": "pending",
                                        "out_dir": str(out_dir),
                                        "note": "",
                                    })

            if not expanded:
                if skipped_done_cnt > 0:
                    raise ValueError(
                        f"检测到 {skipped_done_cnt} 本漫画均已完成汉化（已自动跳过；如需重跑请取消「断点续跑」或勾选「强制覆盖重跑」）。"
                    )
                if filtered_output_cnt > 0:
                    raise ValueError("所选路径仅包含已汉化成品/输出目录，未发现待汉化的英文原版漫画。")
                raise ValueError("未找到可处理的漫画文件（支持 .cbz / .cbr / .zip / .rar / .7z 或图片目录）。")

            if mode == "translate" and sort_by_size:
                expanded.sort(key=lambda x: x["size_mb"])

            self.queue = expanded
            self.mode = mode
            self.running = True
            self.cancel_event.clear()
            self.started_at = time.time()
            self.finished_at = 0.0
            self.current_index = 0
            self.current_issue = ""
            self.current_stage = "starting"
            self.stage_current = 0
            self.stage_total = 0
            self.last_error = ""
            self.logs.clear()
            self.log_seq = 0

        details = [f"模式：{mode}", f"本次待处理 {len(expanded)} 本"]
        if filtered_output_cnt > 0:
            details.append(f"已过滤 {filtered_output_cnt} 项已汉化成品/目录")
        if skipped_done_cnt > 0:
            details.append(f"跳过 {skipped_done_cnt} 本已完成书目")
        self.add_log(f"任务已启动（{'，'.join(details)}）")
        _save_ui_state({
            "input_paths": list(paths),
            "output_root": output_root,
            "task_mode": mode,
            "opt_resume": bool(resume),
            "opt_sort_size": bool(sort_by_size),
            "opt_force": bool(force),
        })
        self.thread = threading.Thread(
            target=self._run_worker,
            args=(resume, force),
            daemon=True,
        )
        self.thread.start()
        return self.status()

    def _on_progress(self, evt: dict[str, Any]) -> None:
        with self.lock:
            self.current_stage = evt.get("stage", self.current_stage)
            self.stage_current = int(evt.get("current", 0))
            self.stage_total = int(evt.get("total", 0))
        msg = evt.get("message", "")
        if msg:
            self.add_log(msg)

    def _run_worker(self, resume: bool, force: bool) -> None:
        try:
            cfg = load_config(DEFAULT_CONFIG_PATH)
            pipe = ComicPipeline(cfg)

            use_overlap = (
                self.mode == "translate"
                and bool(getattr(cfg, "pipeline_overlap", True))
                and cfg.translator.provider == "openai_compatible"
                and len(self.queue) >= 2
            )

            if not use_overlap:
                for idx in range(len(self.queue)):
                    if self.cancel_event.is_set():
                        self.add_log("队列已安全停止。", "warn")
                        break
                    with self.lock:
                        item = self.queue[idx]
                        self.current_index = idx
                        self.current_issue = item["name"]
                        self.stage_current = 0
                        self.stage_total = 1

                    out_dir = Path(item["out_dir"])
                    if self.mode == "translate" and resume and not force and (out_dir / "done.json").exists():
                        with self.lock:
                            item["status"] = "skipped"
                            item["note"] = "已完成（自动跳过）"
                        self.add_log(f"[{idx + 1}/{len(self.queue)}] 跳过已完成: {item['name']}")
                        continue

                    with self.lock:
                        item["status"] = "running"
                    self.add_log(f"━━ [{idx + 1}/{len(self.queue)}] 开始处理: {item['name']} ━━")
                    try:
                        if self.mode == "render":
                            res = pipe.render_from_work_dir(
                                out_dir,
                                on_progress=self._on_progress,
                                cancel_event=self.cancel_event,
                            )
                            note = f"重渲 {res.get('pages_count', 0)} 页 / QA {res.get('qa_warnings', 0)}"
                        else:
                            res = pipe.translate_issue(
                                input_path=item["path"],
                                out_dir=out_dir,
                                force=force,
                                on_progress=self._on_progress,
                                cancel_event=self.cancel_event,
                            )
                            t_s = res.get("timings", {}).get("total_s", 0)
                            note = f"{res.get('pages_count', 0)} 页 / {round(t_s / 60, 1)} 分钟 / QA {res.get('qa_warnings', 0)}"
                        with self.lock:
                            item["status"] = "done"
                            item["note"] = note
                    except InterruptedError:
                        with self.lock:
                            item["status"] = "cancelled"
                            item["note"] = "已安全中止"
                        self.add_log(f"已安全中止: {item['name']}", "warn")
                        break
                    except Exception as exc:
                        with self.lock:
                            item["status"] = "error"
                            item["note"] = str(exc)[:180]
                            self.last_error = str(exc)[:300]
                        self.add_log(f"[错误] {item['name']}: {exc}", "error")
                        if "401" in str(exc) or "402" in str(exc):
                            self.add_log("检测到 API 认证或余额错误，已停止后续队列。", "error")
                            break
                return

            # Cross-book pipeline overlap: book N back stages (cloud translate/render/pack)
            # overlap with book N+1 front stages (extract/detect/OCR), serialized on GPU by gpu_lock.
            self.add_log("⚡ 已启用跨书流水线重叠模式（云端翻译/打包 与 下一本 GPU 检测/OCR 并行）")
            gpu_lock = threading.Lock()
            abort_fatal = threading.Event()

            def _run_tail(t_idx: int, prep_ctx: dict[str, Any]) -> None:
                t_item = self.queue[t_idx]
                try:
                    res = pipe.finish_back_stages(
                        prep_ctx=prep_ctx,
                        force=force,
                        on_progress=self._on_progress,
                        cancel_event=self.cancel_event,
                        gpu_lock=gpu_lock,
                    )
                    t_s = res.get("timings", {}).get("total_s", 0)
                    with self.lock:
                        t_item["status"] = "done"
                        t_item["note"] = f"{res.get('pages_count', 0)} 页 / {round(t_s / 60, 1)} 分钟 / QA {res.get('qa_warnings', 0)}"
                except InterruptedError:
                    with self.lock:
                        t_item["status"] = "cancelled"
                        t_item["note"] = "已安全中止"
                except Exception as exc:
                    with self.lock:
                        t_item["status"] = "error"
                        t_item["note"] = str(exc)[:180]
                        self.last_error = str(exc)[:300]
                    self.add_log(f"[错误] {t_item['name']}: {exc}", "error")
                    if "401" in str(exc) or "402" in str(exc):
                        self.add_log("检测到 API 认证或余额错误，已停止后续队列。", "error")
                        abort_fatal.set()
                        self.cancel_event.set()

            pending_tail: concurrent.futures.Future | None = None
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as tail_pool:
                for idx in range(len(self.queue)):
                    if self.cancel_event.is_set() or abort_fatal.is_set():
                        self.add_log("队列已安全停止。", "warn")
                        break
                    with self.lock:
                        item = self.queue[idx]
                        self.current_index = idx
                        self.current_issue = item["name"]
                        self.stage_current = 0
                        self.stage_total = 1

                    out_dir = Path(item["out_dir"])
                    if resume and not force and (out_dir / "done.json").exists():
                        with self.lock:
                            item["status"] = "skipped"
                            item["note"] = "已完成（自动跳过）"
                        self.add_log(f"[{idx + 1}/{len(self.queue)}] 跳过已完成: {item['name']}")
                        continue

                    with self.lock:
                        item["status"] = "running"
                    self.add_log(f"━━ [{idx + 1}/{len(self.queue)}] 前段（解压/检测/OCR）: {item['name']} ━━")
                    try:
                        prep = pipe.prepare_front_stages(
                            input_path=item["path"],
                            out_dir=out_dir,
                            force=force,
                            on_progress=self._on_progress,
                            cancel_event=self.cancel_event,
                            gpu_lock=gpu_lock,
                        )
                    except InterruptedError:
                        with self.lock:
                            item["status"] = "cancelled"
                            item["note"] = "已安全中止"
                        break
                    except Exception as exc:
                        with self.lock:
                            item["status"] = "error"
                            item["note"] = str(exc)[:180]
                            self.last_error = str(exc)[:300]
                        self.add_log(f"[错误] {item['name']}: {exc}", "error")
                        continue

                    if pending_tail is not None:
                        pending_tail.result()
                        pending_tail = None
                    if abort_fatal.is_set() or self.cancel_event.is_set():
                        break
                    self.add_log(f"↪ 将 {item['name']} 送入后台翻译/渲染打包流水线，准备并行开始下一本")
                    pending_tail = tail_pool.submit(_run_tail, idx, prep)

                if pending_tail is not None:
                    pending_tail.result()
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)[:300]
            self.add_log(f"[致命错误] {exc}", "error")
        finally:
            with self.lock:
                self.running = False
                self.finished_at = time.time()
                self.current_stage = "idle"
            self.add_log("全部队列处理已结束。")


TASKS = TaskManager()


class StartTaskRequest(BaseModel):
    paths: list[str]
    output_root: str = ""
    mode: str = "translate"  # translate | render
    resume: bool = True
    force: bool = False
    sort_by_size: bool = True


class FolderRequest(BaseModel):
    path: str


class TestApiRequest(BaseModel):
    provider: str = "openai_compatible"
    openai_base_url: str = ""
    openai_model: str = ""
    openai_api_key: str = ""
    openai_reasoning_effort: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:14b"


def _list_windows_fonts() -> list[dict[str, str]]:
    fonts_dir = Path("C:/Windows/Fonts")
    candidates = [
        ("微软雅黑粗体 (推荐)", "C:/Windows/Fonts/msyhbd.ttc"),
        ("微软雅黑常规", "C:/Windows/Fonts/msyh.ttc"),
        ("黑体 (SimHei)", "C:/Windows/Fonts/simhei.ttf"),
        ("宋体 (SimSun)", "C:/Windows/Fonts/simsun.ttc"),
        ("楷体 (KaiTi)", "C:/Windows/Fonts/simkai.ttf"),
        ("等线粗体", "C:/Windows/Fonts/Dengb.ttf"),
        ("思源黑体 / Noto Sans SC", "C:/Windows/Fonts/NotoSansSC-Bold.otf"),
    ]
    out = []
    for label, fp in candidates:
        if Path(fp).exists():
            out.append({"label": label, "path": fp})
    if fonts_dir.exists() and not out:
        for p in list(fonts_dir.glob("*.tt*"))[:20]:
            out.append({"label": p.name, "path": str(p).replace("\\", "/")})
    return out


def _pick_dialog(kind: str) -> Any:
    result: dict[str, Any] = {"value": [] if kind == "files" else ""}

    def _run() -> None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            if kind == "files":
                sel = filedialog.askopenfilenames(
                    title="选择漫画文件（可多选）",
                    filetypes=[
                        ("漫画压缩包", "*.cbz *.cbr *.zip *.rar *.7z"),
                        ("所有文件", "*.*"),
                    ],
                )
                result["value"] = list(sel)
            else:
                sel = filedialog.askdirectory(title="选择文件夹")
                result["value"] = sel or ""
        finally:
            root.destroy()

    th = threading.Thread(target=_run)
    th.start()
    th.join(timeout=180)
    return result["value"]


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(APP_ROOT / "ui" / "index.html")


@app.get("/api/system_info")
def system_info() -> dict[str, Any]:
    raw_cfg = load_raw_config_dict(DEFAULT_CONFIG_PATH)
    auto_applied = False
    if raw_cfg.get("auto_hardware_profile", True) and not raw_cfg.get("hardware_fingerprint"):
        auto_applied, profile = maybe_auto_adapt_config(DEFAULT_CONFIG_PATH, force=False)
        hw = profile["hardware"]
        raw_cfg = load_raw_config_dict(DEFAULT_CONFIG_PATH)
    else:
        hw = detect_hardware(raw_cfg)
        profile = recommend_profile(hw)

    cfg = load_config(DEFAULT_CONFIG_PATH)
    marvel_gl_path = Path(cfg.paths.marvel_glossary_dir) / "marvel_glossary.json"
    sevenzip_ok = shutil.which(cfg.archive.sevenzip_exe) is not None

    ctd_path = Path(cfg.detector.onnx_path)
    lama_path = Path(cfg.inpainter.lama_model_path)
    qwen_dir = Path(cfg.ocr.qwen_model_id)
    mr = hw["models_ready"]

    return {
        "app_root": str(APP_ROOT),
        "cuda_ok": hw["cuda_ok"],
        "gpu_name": hw["gpu_name"],
        "vram_gb": hw["vram_gb"],
        "cpu_cores": hw["cpu_cores"],
        "ram_gb": hw["ram_gb"],
        "ort_cuda": hw["ort_cuda"],
        "ort_providers": hw["ort_providers"],
        "sevenzip_ok": sevenzip_ok,
        "models": {
            "ctd": {"ok": mr["ctd"], "path": str(ctd_path)},
            "lama": {"ok": mr["lama"], "path": str(lama_path)},
            "qwen_vl": {"ok": mr["qwen_vl"], "path": str(qwen_dir)},
        },
        "marvel_glossary_ok": marvel_gl_path.exists(),
        "fonts": _list_windows_fonts(),
        "hardware_fingerprint": hw["fingerprint"],
        "hardware_profile": profile,
        "auto_applied": auto_applied,
    }


@app.post("/api/hardware/apply")
def apply_hardware_profile() -> dict[str, Any]:
    _, profile = maybe_auto_adapt_config(DEFAULT_CONFIG_PATH, force=True)
    return {
        "ok": True,
        "profile": profile,
        "config": load_raw_config_dict(DEFAULT_CONFIG_PATH),
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return load_raw_config_dict(DEFAULT_CONFIG_PATH)


@app.get("/api/ui_state")
def get_ui_state() -> dict[str, Any]:
    return _load_ui_state()


@app.post("/api/ui_state")
def update_ui_state(payload: dict[str, Any]) -> dict[str, Any]:
    saved = _save_ui_state(payload)
    return {"ok": True, "state": saved}


@app.post("/api/config")
def update_config(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = dict(payload)
        payload["hardware_fingerprint"] = detect_hardware(payload)["fingerprint"]
        saved = save_config_dict(payload, DEFAULT_CONFIG_PATH)
        return {"ok": True, "config": saved.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"配置校验失败: {exc}")


@app.post("/api/config/clear_key")
def clear_api_key() -> dict[str, Any]:
    cfg = load_raw_config_dict(DEFAULT_CONFIG_PATH)
    cfg["translator"]["openai_api_key"] = ""
    save_config_dict(cfg, DEFAULT_CONFIG_PATH)
    return {"ok": True}


@app.post("/api/pick_files")
def pick_files() -> dict[str, Any]:
    return {"paths": _pick_dialog("files")}


@app.post("/api/pick_folder")
def pick_folder() -> dict[str, Any]:
    return {"path": _pick_dialog("folder")}


@app.post("/api/open_folder")
def open_folder(req: FolderRequest) -> dict[str, Any]:
    p = Path(req.path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="目录不存在")
    target = p if p.is_dir() else p.parent
    if sys.platform == "win32":
        os.startfile(str(target))
    return {"ok": True, "opened": str(target)}


@app.post("/api/test_api")
def test_api(req: TestApiRequest) -> dict[str, Any]:
    t0 = time.time()
    if req.provider == "local_hf":
        return {"ok": True, "latency_ms": 0, "reply": "本地 Qwen3-VL 无需网络接口"}
    try:
        if req.provider == "ollama":
            url = req.ollama_base_url.rstrip("/") + "/api/chat"
            payload = {
                "model": req.ollama_model,
                "stream": False,
                "messages": [{"role": "user", "content": "Reply OK only."}],
            }
            with httpx.Client(timeout=20.0) as client:
                r = client.post(url, json=payload)
                r.raise_for_status()
                reply = r.json()["message"]["content"].strip()
            return {"ok": True, "latency_ms": int((time.time() - t0) * 1000), "reply": reply[:60]}

        api_key = req.openai_api_key.strip() or os.environ.get("COMIC_TL_API_KEY", "").strip()
        if not api_key:
            return {"ok": False, "error": "请先填写 API Key"}
        url = req.openai_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if "opencode.ai" in req.openai_base_url:
            headers["x-opencode-session"] = "comic-translator-test"
        body: dict[str, Any] = {
            "model": req.openai_model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply OK"}],
        }
        if req.openai_reasoning_effort:
            body["reasoning_effort"] = req.openai_reasoning_effort
        with httpx.Client(timeout=20.0) as client:
            r = client.post(url, headers=headers, json=body)
            r.raise_for_status()
            reply = r.json()["choices"][0]["message"]["content"].strip()
        return {"ok": True, "latency_ms": int((time.time() - t0) * 1000), "reply": reply[:60]}
    except Exception as exc:
        return {"ok": False, "latency_ms": int((time.time() - t0) * 1000), "error": str(exc)[:240]}


@app.get("/api/glossary")
def get_glossary() -> dict[str, Any]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    local_p = Path(cfg.paths.glossary_path)
    local_data: dict[str, str] = {}
    if local_p.exists():
        local_data = json.loads(local_p.read_text(encoding="utf-8"))

    marvel_p = Path(cfg.paths.marvel_glossary_dir) / "marvel_glossary.json"
    marvel_count = 0
    marvel_sample: list[dict[str, Any]] = []
    if marvel_p.exists():
        md = json.loads(marvel_p.read_text(encoding="utf-8"))
        entries = md.get("entries", []) if isinstance(md, dict) else md
        marvel_count = len(entries)
        for e in entries[:40]:
            marvel_sample.append({"en": e.get("en", ""), "zh": e.get("zh", ""), "category": e.get("category", "")})
    return {
        "local_path": str(local_p),
        "local": local_data,
        "marvel_count": marvel_count,
        "marvel_sample": marvel_sample,
    }


@app.post("/api/glossary")
def save_glossary(payload: dict[str, str]) -> dict[str, Any]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    local_p = Path(cfg.paths.glossary_path)
    local_p.parent.mkdir(parents=True, exist_ok=True)
    cleaned = {str(k).strip(): str(v).strip() for k, v in payload.items() if str(k).strip() and str(v).strip()}
    local_p.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "count": len(cleaned)}


@app.post("/api/tasks/start")
def start_tasks(req: StartTaskRequest) -> dict[str, Any]:
    try:
        return TASKS.start(
            paths=req.paths,
            output_root=req.output_root,
            mode=req.mode,
            resume=req.resume,
            force=req.force,
            sort_by_size=req.sort_by_size,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tasks/stop")
def stop_tasks() -> dict[str, Any]:
    stopped = TASKS.stop()
    return {"ok": True, "stopping": stopped}


@app.get("/api/tasks/status")
def tasks_status(since_seq: int = Query(default=0)) -> dict[str, Any]:
    return TASKS.status(since_seq=since_seq)


@app.get("/api/preview/list")
def preview_list(work_dir: str = Query(...)) -> dict[str, Any]:
    wd = Path(work_dir)
    if not wd.exists() or not wd.is_dir():
        raise HTTPException(status_code=404, detail="工作目录不存在")
    pages_dir = wd / "pages"
    if not pages_dir.exists():
        return {"work_dir": str(wd), "pages": []}
    pages = sorted(
        [p.name for p in pages_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=natural_key,
    )
    qa_cnt = 0
    qa_p = wd / "qa_report.json"
    if qa_p.exists():
        try:
            qa_cnt = int(json.loads(qa_p.read_text(encoding="utf-8")).get("warnings_count", 0))
        except Exception:
            pass
    return {"work_dir": str(wd), "pages": pages, "qa_warnings": qa_cnt}


@app.get("/api/preview/image")
def preview_image(
    work_dir: str = Query(...),
    page_name: str = Query(...),
    kind: str = Query(default="translated"),
) -> FileResponse:
    wd = Path(work_dir)
    if kind == "translated":
        target = wd / "pages" / Path(page_name).name
    else:
        m = re.search(r"(\d+)", page_name)
        idx = int(m.group(1)) if m else 0
        src_dir = wd / "src"
        imgs = sorted(
            [p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: natural_key(p.relative_to(src_dir).as_posix()),
        )
        if idx < 0 or idx >= len(imgs):
            raise HTTPException(status_code=404, detail="未找到对应原图")
        target = imgs[idx]
    if not target.exists():
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Comic Translator Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    maybe_auto_adapt_config(DEFAULT_CONFIG_PATH, force=False)

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"漫画 AI 汉化工具可视化界面已启动: {url}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
