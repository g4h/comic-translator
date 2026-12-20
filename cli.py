from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
from pathlib import Path

from comic_tl.config import DEFAULT_CONFIG_PATH, load_config
from comic_tl.hardware import maybe_auto_adapt_config
from comic_tl.pipeline import ComicPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="comic_tl",
        description="Automated Western/Marvel Comic Translator & Typesetter (Portable Edition)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Path to config.yaml (defaults to {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--no-auto-hw",
        action="store_true",
        help="Disable automatic hardware profile adaptation on startup",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("translate", help="Translate a single comic archive (.cbr/.cbz/.rar/.zip/.7z) or folder")
    p_tr.add_argument("input", type=str, help="Input comic archive or image folder")
    p_tr.add_argument("--out", type=str, default=None, help="Output work directory")
    p_tr.add_argument("--provider", choices=["local_hf", "openai_compatible", "ollama"], default=None)
    p_tr.add_argument("--ocr", choices=["qwen_vl", "hybrid", "rapidocr"], default=None)
    p_tr.add_argument("--stage", choices=["detect", "ocr", "translate"], default=None, help="Stop after stage")
    p_tr.add_argument("--force", action="store_true", help="Ignore cached intermediate JSON files")

    p_bat = sub.add_parser("batch", help="Batch translate all archives in a folder or nested story-arc zip")
    p_bat.add_argument("input", type=str, help="Root folder or nested zip")
    p_bat.add_argument("--out", type=str, required=True, help="Output root directory")
    p_bat.add_argument("--provider", choices=["local_hf", "openai_compatible", "ollama"], default=None)
    p_bat.add_argument("--ocr", choices=["qwen_vl", "hybrid", "rapidocr"], default=None)
    p_bat.add_argument("--force", action="store_true", help="Reprocess already completed issues")

    p_ren = sub.add_parser("render", help="Fast re-render PDF/CBZ after editing 03_translate.json")
    p_ren.add_argument("work_dir", type=str, help="Existing issue work directory")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg_path = args.config or DEFAULT_CONFIG_PATH
    if not args.no_auto_hw:
        maybe_auto_adapt_config(cfg_path, force=False)
    cfg = load_config(args.config)

    if getattr(args, "provider", None):
        cfg.translator.provider = args.provider
    if getattr(args, "ocr", None):
        cfg.ocr.engine = args.ocr

    needs_tl = (args.command == "batch") or (
        args.command == "translate" and getattr(args, "stage", None) not in ("detect", "ocr")
    )
    if needs_tl and cfg.translator.provider == "openai_compatible" and not cfg.translator.resolve_api_key():
        raise SystemExit(
            "[错误] 当前为云端 API 翻译模式，但未检测到 API Key。请先在 config.yaml 填写 openai_api_key，"
            "设置环境变量 COMIC_TL_API_KEY，或使用 --provider local_hf / ollama。"
        )

    pipe = ComicPipeline(cfg)

    if args.command == "translate":
        inp = Path(args.input)
        out_dir = Path(args.out) if args.out else inp.parent / f"{inp.stem}_CN"
        res = pipe.translate_issue(
            input_path=inp,
            out_dir=out_dir,
            force=args.force,
            stop_after=args.stage,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "batch":
        res = pipe.batch_translate(args.input, args.out, force=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "render":
        res = pipe.render_from_work_dir(args.work_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
