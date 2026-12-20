from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Iterable

import pymupdf as fitz

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ARCHIVE_EXTS = {".cbr", ".cbz", ".rar", ".zip", ".7z"}


def natural_key(name: str) -> list:
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


def is_ignored_image(path: Path, ignore_patterns: Iterable[str]) -> bool:
    stem = path.stem.lower()
    for pat in ignore_patterns:
        p = pat.lower().strip()
        if p and p in stem:
            return True
    return False


def _extract_zip(archive_path: Path, dest_dir: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dest_dir)


def _extract_7z(archive_path: Path, dest_dir: Path, sevenzip_exe: str = "7z") -> None:
    cmd = [sevenzip_exe, "x", "-y", f"-o{dest_dir}", str(archive_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"7z extraction failed for {archive_path} (code {res.returncode}):\n{res.stdout}\n{res.stderr}"
        )


def extract_archive(
    input_path: str | Path,
    src_dir: str | Path,
    sevenzip_exe: str = "7z",
    ignore_patterns: Iterable[str] = (),
) -> list[Path]:
    """Extract an archive (or collect images from a folder) and return sorted page paths."""
    inp = Path(input_path)
    out = Path(src_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    existing = [
        p
        for p in out.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not is_ignored_image(p, ignore_patterns)
    ]
    if existing:
        existing.sort(key=lambda p: natural_key(p.relative_to(out).as_posix()))
        return existing

    if inp.is_dir():
        for p in inp.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rel = p.relative_to(inp)
                target = out / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
    elif inp.is_file():
        ext = inp.suffix.lower()
        if ext in {".zip", ".cbz"}:
            try:
                _extract_zip(inp, out)
            except zipfile.BadZipFile:
                _extract_7z(inp, out, sevenzip_exe=sevenzip_exe)
        elif ext in {".rar", ".cbr", ".7z"}:
            _extract_7z(inp, out, sevenzip_exe=sevenzip_exe)
        else:
            raise ValueError(f"Unsupported input format: {inp}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {inp}")

    pages = [
        p
        for p in out.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not is_ignored_image(p, ignore_patterns)
    ]
    pages.sort(key=lambda p: natural_key(p.relative_to(out).as_posix()))
    if not pages:
        raise RuntimeError(f"No comic page images found inside {inp}")
    return pages


_WORK_DIR_NAMES = {
    "_extracted_batch",
    "__pycache__",
    "src",
    "pages",
    "masks",
    "qa",
    "_verify_samples",
}
_WORK_MARKER_FILES = (
    "done.json",
    "issue_meta.json",
    "01_detect.json",
    "02_ocr.json",
    "03_translate.json",
)


def is_work_output_dir(path: Path) -> bool:
    """Return True if path is a generated translation output/work directory."""
    name_low = path.name.lower()
    if name_low.endswith("_cn") or name_low in _WORK_DIR_NAMES:
        return True
    try:
        return any((path / marker).exists() for marker in _WORK_MARKER_FILES)
    except OSError:
        return False


def is_translated_output_archive(path: Path) -> bool:
    """Return True if an archive filename marks it as an already-translated output."""
    stem = path.stem
    return ("中文汉化" in stem) or ("[汉化" in stem) or stem.lower().endswith("_cn")


def scan_source_archives(root_path: str | Path) -> tuple[list[Path], int]:
    """Walk root_path for source comic archives, pruning *_CN/work dirs and translated outputs."""
    root = Path(root_path)
    found: list[Path] = []
    filtered_count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames, key=natural_key):
            if is_work_output_dir(cur / d):
                filtered_count += 1
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames, key=natural_key):
            fp = cur / fn
            if fp.suffix.lower() not in ARCHIVE_EXTS:
                continue
            if is_translated_output_archive(fp):
                filtered_count += 1
                continue
            found.append(fp)

    found.sort(key=lambda p: natural_key(p.relative_to(root).as_posix()))
    return found, filtered_count


def discover_batch_inputs(root_path: str | Path, scratch_extract_dir: str | Path, sevenzip_exe: str = "7z") -> list[Path]:
    """Find all source comic archives in a directory or nested story-arc archive."""
    root = Path(root_path)
    if root.is_file():
        ext = root.suffix.lower()
        if ext in {".zip", ".rar", ".7z"}:
            # Check if it's a nested archive of comic issues or a single comic
            sub_dir = Path(scratch_extract_dir) / root.stem
            sub_dir.mkdir(parents=True, exist_ok=True)
            if not any(sub_dir.iterdir()):
                if ext == ".zip":
                    try:
                        _extract_zip(root, sub_dir)
                    except zipfile.BadZipFile:
                        _extract_7z(root, sub_dir, sevenzip_exe=sevenzip_exe)
                else:
                    _extract_7z(root, sub_dir, sevenzip_exe=sevenzip_exe)
            nested_archives = sorted(
                [
                    p
                    for p in sub_dir.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in ARCHIVE_EXTS
                    and not is_translated_output_archive(p)
                ],
                key=lambda p: natural_key(p.name),
            )
            if nested_archives:
                return nested_archives
        return [root]

    if root.is_dir():
        found, _ = scan_source_archives(root)
        return found

    raise FileNotFoundError(f"Batch root not found: {root}")


def export_cbz(page_paths: list[Path], out_cbz: str | Path) -> Path:
    """Package JPEG pages into CBZ using ZIP_STORED (JPEG is already compressed, 10-20x faster)."""
    out = Path(out_cbz)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(page_paths, key=lambda x: natural_key(x.name)):
            zf.write(p, arcname=p.name)
    return out


def export_pdf(page_paths: list[Path], out_pdf: str | Path) -> Path:
    """Losslessly embed JPEG comic pages into a crisp PDF via PyMuPDF."""
    out = Path(out_pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for p in sorted(page_paths, key=lambda x: natural_key(x.name)):
            img_doc = fitz.open(str(p))
            rect = img_doc[0].rect
            pdf_bytes = img_doc.convert_to_pdf()
            img_doc.close()
            img_pdf = fitz.open("pdf", pdf_bytes)
            page = doc.new_page(width=rect.width, height=rect.height)
            page.show_pdf_page(rect, img_pdf, 0)
            img_pdf.close()
        doc.save(str(out), garbage=3, deflate=True)
    finally:
        doc.close()
    return out
