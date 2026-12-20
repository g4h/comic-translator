from __future__ import annotations

import subprocess
import time
from pathlib import Path

import requests

APP_ROOT = Path(__file__).resolve().parent
MODELS_DIR = APP_ROOT / "models"
CTD_URL = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx"
LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
MS_API = "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-VL-4B-Instruct/repo/files?Revision=master"
MS_RAW = "https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct/resolve/master"
NO_PROXY = {"http": None, "https": None}


def download_with_curl(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[curl] downloading {dest.name} from {url} ...")
    res = subprocess.run(["curl.exe", "-fL", "--retry", "3", "-o", str(tmp), url])
    if res.returncode != 0:
        raise RuntimeError(f"curl failed for {url} (code {res.returncode})")
    tmp.replace(dest)
    print(f"[ok] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def download_file_requests(url: str, dest: Path, expected_size: int, proxies: dict | None = None) -> None:
    if dest.exists() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        print(f"[skip] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    mode = "ab" if existing > 0 else "wb"

    for attempt in range(5):
        try:
            with requests.get(url, headers=headers, proxies=proxies, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                if r.status_code == 200 and existing > 0:
                    mode = "wb"
                    existing = 0
                total = expected_size or int(r.headers.get("content-length", 0)) + existing
                done = existing
                t0 = time.time()
                last_log = t0
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last_log >= 5.0 and total > 10_000_000:
                            spd = (done - existing) / max(0.1, now - t0) / 1e6
                            pct = done * 100.0 / total if total else 0.0
                            print(f"  {dest.name}: {done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) @ {spd:.2f} MB/s", flush=True)
                            last_log = now
            break
        except Exception as e:
            print(f"  [retry {attempt+1}/5] {dest.name}: {e}", flush=True)
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            mode = "ab" if existing > 0 else "wb"
            time.sleep(2)

    if expected_size > 0 and tmp.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: {tmp.stat().st_size} != {expected_size}")
    tmp.replace(dest)
    print(f"[ok] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def download_qwen_from_modelscope(dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(MS_API, proxies=NO_PROXY, timeout=20)
    r.raise_for_status()
    files = [f for f in r.json()["Data"]["Files"] if f["Type"] == "blob"]
    for f in files:
        name = f["Name"]
        if name.startswith(".") or name == "README.md":
            continue
        size = int(f["Size"])
        download_file_requests(f"{MS_RAW}/{name}", dest_dir / name, expected_size=size, proxies=NO_PROXY)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Models dir] {MODELS_DIR}")
    download_with_curl(CTD_URL, MODELS_DIR / "comictextdetector.pt.onnx")
    download_with_curl(LAMA_URL, MODELS_DIR / "big-lama.pt")
    download_qwen_from_modelscope(MODELS_DIR / "Qwen3-VL-4B-Instruct")
    print("All models ready!")


if __name__ == "__main__":
    main()
