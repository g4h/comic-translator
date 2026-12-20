from __future__ import annotations

import datetime
import html
import os
import re
import shutil
import subprocess
import uuid
import zipfile
from pathlib import Path
from typing import Iterable

import pymupdf as fitz
from PIL import Image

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
    """Losslessly embed JPEG/PNG comic pages (and safely convert WebP) into a crisp PDF via PyMuPDF."""
    out = Path(out_pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for p in sorted(page_paths, key=lambda x: natural_key(x.name)):
            try:
                img_doc = fitz.open(str(p))
                rect = img_doc[0].rect
                pdf_bytes = img_doc.convert_to_pdf()
                img_doc.close()
            except Exception:
                import io

                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    buf = io.BytesIO()
                    rgb.save(buf, format="PNG")
                    img_doc = fitz.open(stream=buf.getvalue(), filetype="png")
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


def export_epub(
    page_paths: list[Path],
    out_epub: str | Path,
    title: str | None = None,
) -> Path:
    """Package JPEG comic pages into a zero-dependency fixed-layout EPUB 3 archive.

    Compatible with Kindle (Send to Kindle), Apple Books, Kobo, Calibre, and 微信读书.
    Images are stored with ZIP_STORED (JPEG is already compressed) for CBZ-like speed.
    """
    out = Path(out_epub)
    out.parent.mkdir(parents=True, exist_ok=True)
    sorted_pages = sorted(page_paths, key=lambda x: natural_key(x.name))
    if not sorted_pages:
        raise ValueError("Cannot export empty EPUB: no page images provided")

    book_title = (title or out.stem).strip()
    esc_title = html.escape(book_title, quote=True)
    book_uuid = f"urn:uuid:{uuid.uuid4()}"
    modified = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Read dimensions from JPEG headers only (no pixel decode)
    page_sizes: list[tuple[int, int]] = []
    for p in sorted_pages:
        with Image.open(p) as im:
            page_sizes.append(im.size)
    first_w, first_h = page_sizes[0]

    def _mime(p: Path) -> str:
        ext = p.suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if ext == ".png":
            return "image/png"
        if ext == ".webp":
            return "image/webp"
        return "image/jpeg"

    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '  <rootfiles>\n'
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        '  </rootfiles>\n'
        '</container>\n'
    )

    styles_css = (
        "@page { margin: 0; padding: 0; }\n"
        "html, body { margin: 0; padding: 0; width: 100%; height: 100%; background: #000; overflow: hidden; }\n"
        ".page { margin: 0; padding: 0; width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; }\n"
        ".page img { display: block; width: 100%; height: 100%; object-fit: contain; }\n"
    )

    manifest_items = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="css" href="styles.css" media-type="text/css"/>',
    ]
    spine_items: list[str] = []
    nav_items: list[str] = []

    for i, p in enumerate(sorted_pages):
        img_name = f"page_{i:04d}{p.suffix.lower() or '.jpg'}"
        xhtml_name = f"page_{i:04d}.xhtml"
        img_props = ' properties="cover-image"' if i == 0 else ""
        manifest_items.append(
            f'    <item id="img_{i:04d}" href="images/{img_name}" media-type="{_mime(p)}"{img_props}/>'
        )
        manifest_items.append(
            f'    <item id="page_{i:04d}" href="pages/{xhtml_name}" media-type="application/xhtml+xml"/>'
        )
        spine_items.append(f'    <itemref idref="page_{i:04d}"/>')
        if i == 0:
            nav_items.append(f'        <li><a href="pages/{xhtml_name}">封面</a></li>')
        elif i == 1:
            nav_items.append(f'        <li><a href="pages/{xhtml_name}">正文开始</a></li>')

    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="bookid">{book_uuid}</dc:identifier>\n'
        f'    <dc:title>{esc_title}</dc:title>\n'
        '    <dc:language>zh-CN</dc:language>\n'
        f'    <meta property="dcterms:modified">{modified}</meta>\n'
        '    <meta property="rendition:layout">pre-paginated</meta>\n'
        '    <meta property="rendition:orientation">auto</meta>\n'
        '    <meta property="rendition:spread">none</meta>\n'
        '    <meta name="fixed-layout" content="true"/>\n'
        f'    <meta name="original-resolution" content="{first_w}x{first_h}"/>\n'
        '  </metadata>\n'
        '  <manifest>\n'
        + "\n".join(manifest_items)
        + '\n  </manifest>\n'
        '  <spine page-progression-direction="ltr">\n'
        + "\n".join(spine_items)
        + '\n  </spine>\n'
        '</package>\n'
    )

    nav_xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="zh-CN">\n'
        '  <head>\n'
        '    <meta charset="utf-8"/>\n'
        f'    <title>{esc_title}</title>\n'
        '  </head>\n'
        '  <body>\n'
        '    <nav epub:type="toc" id="toc">\n'
        '      <h1>目录</h1>\n'
        '      <ol>\n'
        + "\n".join(nav_items)
        + '\n      </ol>\n'
        '    </nav>\n'
        '  </body>\n'
        '</html>\n'
    )

    with zipfile.ZipFile(out, "w") as zf:
        # EPUB spec: mimetype MUST be first and uncompressed (ZIP_STORED)
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/styles.css", styles_css, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", content_opf, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)

        for i, (p, (pw, ph)) in enumerate(zip(sorted_pages, page_sizes)):
            img_name = f"page_{i:04d}{p.suffix.lower() or '.jpg'}"
            xhtml_name = f"page_{i:04d}.xhtml"
            zf.write(p, arcname=f"OEBPS/images/{img_name}", compress_type=zipfile.ZIP_STORED)
            page_xhtml = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE html>\n'
                '<html xmlns="http://www.w3.org/1999/xhtml" lang="zh-CN">\n'
                '  <head>\n'
                '    <meta charset="utf-8"/>\n'
                f'    <meta name="viewport" content="width={pw}, height={ph}"/>\n'
                f'    <title>{esc_title} - {i + 1}</title>\n'
                '    <link rel="stylesheet" type="text/css" href="../styles.css"/>\n'
                '  </head>\n'
                '  <body>\n'
                f'    <div class="page"><img src="../images/{img_name}" alt="Page {i + 1}"/></div>\n'
                '  </body>\n'
                '</html>\n'
            )
            zf.writestr(f"OEBPS/pages/{xhtml_name}", page_xhtml, compress_type=zipfile.ZIP_DEFLATED)

    return out
