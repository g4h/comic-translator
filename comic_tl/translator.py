from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from comic_tl.config import TranslatorConfig
from comic_tl.ocr import SharedQwenVL

SYSTEM_PROMPT = """你是一位资深的漫威美漫汉化组主笔翻译。
你的任务是将一批按阅读顺序排列的美漫英文台词/旁白翻译成地道、自然、有戏剧张力的简体中文。

翻译准则：
1. 忠实原意但拒绝死板直译（如“changed who I am”译为“改变了我/改变了我的本性”，“groveling”译为“卑躬屈膝”而非“谄媚”，“proceed”译为“开始汇报吧”而非“前进”，“you're soaking”译为“浑身都湿透了”）。
2. 保持台词简洁凝练，以适配漫画气泡与旁白框排版；破折号用“——”，省略号用“……”。
3. 上下文连贯：如果相邻条目之间用“--”或“...”衔接为同一句话，译文也要自然衔接；若提供了【前文剧情参考（只读，切勿输出译文）】，仅将其用于理解前文语境、说话人与跨批衔接，严禁翻译或输出参考条目。
4. 若遇到明显是孤立无意义的字母碎片或单纯的杂志标题 Logo，可保留原文或按常见译名处理。
5. 严格遵守下方给出的【专有名词术语表】。
6. 剧情台词与旁白中出现的普通非漫威英文人名、地名一律按常见中文习惯规范音译，避免中英文混排。
7. 遇到目录、演职员表或画师署名等条目时，统一按规范中文音译完整姓名，不得出现前半英文、后半中文的半译混排。
8. 严禁输出无意义的超长重复字符循环（如连续数十个“HA”或“哈”）。
9. 严格只输出一个合法的 JSON 对象，格式为 {"块ID": "中文译文", ...}，且只能包含【待翻译台词列表】中的块 ID，不要输出任何前文参考、解释、Markdown 标记或多余文本。"""


_RE_REPEAT_LOOP = re.compile(r"(.{1,4}?)\1{7,}")


def sanitize_translation(zh: str, en: str = "") -> str:
    """Collapse pathological repetitive LLM/OCR loops (e.g. 'HAHAHAHAHAHA...')."""
    s = (zh or "").strip()
    if not s:
        return s
    s = _RE_REPEAT_LOOP.sub(lambda m: m.group(1) * 4, s)
    limit = max(120, len(en or "") * 3)
    if len(s) > limit and (len(set(s)) / float(max(1, len(s)))) < 0.12:
        s = _RE_REPEAT_LOOP.sub(lambda m: m.group(1) * 3, s[:limit]).strip()
    return s


def load_glossary(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): str(v) for k, v in data.items()}


_CARRY_STOPWORDS = {
    "captain", "doctor", "super", "world", "black", "white", "green", "iron",
    "spider", "master", "leader", "agent", "general", "secret", "house", "power",
    "powers", "great", "first", "order", "force", "guard", "squad", "corps",
    "united", "marvel", "empire", "america", "human", "stone", "earth", "dark",
    "king", "queen", "lord", "lady", "star", "blue", "gold", "silver", "night",
    "shadow", "winter", "crimson", "ultimate", "amazing", "uncanny", "all-new",
    "professor", "mister", "miss", "young", "new", "red", "war", "city", "island",
    "hail", "hydra", "skull", "strange", "soldier", "ghost", "rider", "goblin",
    "witch", "scarlet", "panther", "widow", "falcon", "vision", "storm", "beast",
    "angel", "bishop", "domino", "cable", "blade", "venom", "sentinel", "sinister",
}


class GlossaryResolver:
    """Two-layer Marvel glossary matcher:
    1) Master Marvel Glossary (./glossary/marvel_glossary.json + glossary_matcher.py)
       with alias matching, ambiguity filtering, and issue-wide surname carry-over.
    2) Local/series glossary.json (word-boundary matched) which overrides Layer 1 on conflicts.
    """

    def __init__(
        self,
        local_glossary: dict[str, str] | None = None,
        marvel_glossary_dir: str | Path | None = None,
        min_priority: int = 3,
        max_terms: int = 80,
        include_ambiguous: bool = False,
        extra_local_glossary: dict[str, str] | None = None,
    ) -> None:
        self.min_priority = min_priority
        self.max_terms = max_terms
        self.include_ambiguous = include_ambiguous

        merged_local: dict[str, str] = {}
        canon_local_key: dict[str, str] = {}
        for src in (local_glossary or {}, extra_local_glossary or {}):
            for k, v in src.items():
                ks, vs = str(k).strip(), str(v).strip()
                if not ks or not vs:
                    continue
                low = ks.lower()
                if low in canon_local_key and canon_local_key[low] != ks:
                    merged_local.pop(canon_local_key[low], None)
                canon_local_key[low] = ks
                merged_local[ks] = vs

        self.local_glossary = merged_local
        self._local_patterns: list[tuple[str, str, re.Pattern[str]]] = [
            (
                en,
                zh,
                re.compile(r"(?<![A-Za-z0-9])" + re.escape(en) + r"(?![A-Za-z0-9])", re.IGNORECASE),
            )
            for en, zh in self.local_glossary.items()
        ]

        self._matcher = None
        self._marvel_data: dict[str, Any] | None = None
        self._marvel_fallback_patterns: list[tuple[str, str, int, re.Pattern[str]]] = []
        self._marvel_loaded: int = 0
        self._issue_carry_patterns: list[tuple[dict[str, Any], re.Pattern[str]]] = []

        self._load_marvel_master(marvel_glossary_dir)

    def _load_marvel_master(self, marvel_glossary_dir: str | Path | None) -> None:
        env_json = os.environ.get("MARVEL_GLOSSARY_JSON", "").strip()
        target = Path(env_json) if env_json else (Path(marvel_glossary_dir) if marvel_glossary_dir else None)
        if target is None or not target.exists():
            return

        if target.is_dir():
            json_path = target / "marvel_glossary.json"
            matcher_path = target / "glossary_matcher.py"
        else:
            json_path = target
            matcher_path = target.parent / "glossary_matcher.py"

        if not json_path.exists():
            return

        if matcher_path.exists():
            spec = importlib.util.spec_from_file_location("marvel_glossary_matcher", str(matcher_path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self._matcher = mod
                self._marvel_data = mod.load_glossary(str(json_path))
                entries = (
                    self._marvel_data.get("entries", [])
                    if isinstance(self._marvel_data, dict)
                    else self._marvel_data
                )
                self._marvel_loaded = len(entries)
                return

        # Fallback if JSON exists without glossary_matcher.py
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("entries", []) if isinstance(data, dict) else data
        self._marvel_loaded = len(entries)
        for e in entries:
            if e.get("priority", 3) > self.min_priority:
                continue
            en, zh = str(e.get("en", "")).strip(), str(e.get("zh", "")).strip()
            if not en or not zh:
                continue
            rx = re.compile(r"(?<![A-Za-z0-9])" + re.escape(en) + r"(?![A-Za-z0-9])", re.IGNORECASE)
            self._marvel_fallback_patterns.append((en, zh, int(e.get("priority", 3)), rx))

    @staticmethod
    def _build_carry_regex(en_term: str) -> re.Pattern[str] | None:
        tokens = re.findall(r"[A-Za-z]{4,}", en_term)
        if len(tokens) < 2:
            return None
        distinctive = [t for t in tokens if t.lower() not in _CARRY_STOPWORDS]
        if not distinctive:
            return None
        pat = "|".join(re.escape(t) for t in distinctive)
        return re.compile(r"(?<![A-Za-z0-9])(?:" + pat + r")(?![A-Za-z0-9])", re.IGNORECASE)

    def prepare_issue(self, all_texts: list[str]) -> dict[str, Any]:
        """Scan the full issue once to cache issue-wide Marvel matches for surname carry-over."""
        self._issue_carry_patterns = []
        marvel_terms: dict[str, str] = {}
        joined = "\n".join(str(t) for t in all_texts)

        if self._matcher is not None and self._marvel_data is not None:
            hits = self._matcher.find_matches(
                all_texts,
                self._marvel_data,
                min_priority=self.min_priority,
                include_ambiguous=self.include_ambiguous,
                max_terms=0,
            )
            seen_ids: set[str] = set()
            for h in hits:
                e = h["entry"]
                eid = str(e.get("id", e["en"]))
                if eid in seen_ids:
                    continue
                seen_ids.add(eid)
                marvel_terms[e["en"]] = e["zh"]
                is_person = str(e.get("id", "")).startswith(("H-", "V-")) or e.get("category") in ("英雄与反英雄", "反派")
                rx = self._build_carry_regex(e["en"]) if is_person else None
                if rx is not None:
                    self._issue_carry_patterns.append((e, rx))
        elif self._marvel_fallback_patterns:
            for en, zh, _, rx in self._marvel_fallback_patterns:
                if rx.search(joined):
                    marvel_terms[en] = zh

        local_terms: dict[str, str] = {}
        for en, zh, rx in self._local_patterns:
            if rx.search(joined):
                local_terms[en] = zh

        combined: dict[str, str] = {}
        canon_map: dict[str, str] = {}
        for en, zh in marvel_terms.items():
            canon_map[en.lower()] = en
            combined[en] = zh
        for en, zh in local_terms.items():
            old = canon_map.get(en.lower())
            if old and old != en:
                combined.pop(old, None)
            canon_map[en.lower()] = en
            combined[en] = zh

        return {
            "marvel_loaded": self._marvel_loaded,
            "marvel_matched": len(marvel_terms),
            "local_matched": len(local_terms),
            "terms": combined,
        }

    def match_batch(self, batch_items: list[dict[str, str]]) -> dict[str, str]:
        """Return merged {English term: Chinese translation} for a single translation chunk."""
        chunk_texts = [it["text"] for it in batch_items]
        joined = "\n".join(chunk_texts)

        # Layer 1: Master Marvel Glossary -> list of (canonical_lower, display_key, zh, priority)
        marvel_hits: dict[str, tuple[str, str, int]] = {}
        if self._matcher is not None and self._marvel_data is not None:
            hits = self._matcher.find_matches(
                chunk_texts,
                self._marvel_data,
                min_priority=self.min_priority,
                include_ambiguous=self.include_ambiguous,
                max_terms=self.max_terms,
            )
            for h in hits:
                e = h["entry"]
                canon = e["en"].lower()
                if canon in marvel_hits:
                    continue
                if h.get("via_alias") and h["surface"].lower() != canon:
                    disp = f"{e['en']} ({h['surface']})"
                else:
                    disp = e["en"]
                marvel_hits[canon] = (disp, e["zh"], int(e.get("priority", 3)))

            # Issue-wide partial-name carry-over (e.g. Helmut Zemo -> Zemo)
            for e, carry_rx in self._issue_carry_patterns:
                canon = e["en"].lower()
                if canon not in marvel_hits and carry_rx.search(joined):
                    marvel_hits[canon] = (e["en"], e["zh"], int(e.get("priority", 3)))
        elif self._marvel_fallback_patterns:
            for en, zh, prio, rx in self._marvel_fallback_patterns:
                if rx.search(joined):
                    marvel_hits[en.lower()] = (en, zh, prio)

        # Layer 2: Local glossary (word-boundary matched, overrides Layer 1 on conflict)
        local_hits: list[tuple[str, str]] = []
        for en, zh, rx in self._local_patterns:
            if rx.search(joined):
                marvel_hits.pop(en.lower(), None)
                local_hits.append((en, zh))

        # Enforce max_terms: keep all local overrides + highest-priority Marvel terms
        budget = max(0, self.max_terms - len(local_hits)) if self.max_terms else len(marvel_hits)
        ordered_marvel = sorted(marvel_hits.values(), key=lambda x: x[2])[:budget]

        out: dict[str, str] = {}
        for disp, zh, _ in ordered_marvel:
            out[disp] = zh
        for en, zh in local_hits:
            out[en] = zh
        return out


def _relevant_glossary(
    glossary: dict[str, str] | GlossaryResolver,
    batch_items: list[dict[str, str]],
) -> dict[str, str]:
    if isinstance(glossary, GlossaryResolver):
        return glossary.match_batch(batch_items)
    return GlossaryResolver(local_glossary=glossary).match_batch(batch_items)


def _extract_json_dict(raw: str) -> dict[str, str]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in model output:\n{cleaned[:400]}")
    sub = cleaned[start : end + 1]
    try:
        obj = json.loads(sub)
    except json.JSONDecodeError:
        # Tolerant fallback: strip trailing commas and literal control chars inside strings
        repaired = re.sub(r",\s*}", "}", sub)
        repaired = repaired.replace("\r\n", "\\n").replace("\r", "\\n")
        obj = json.loads(repaired)
    if not isinstance(obj, dict):
        raise ValueError("Model output JSON is not an object")
    return {str(k): str(v).strip() for k, v in obj.items()}


def _build_user_prompt(
    batch_items: list[dict[str, str]],
    glossary: dict[str, str] | GlossaryResolver,
    prev_context: list[str] | None = None,
) -> str:
    rel_gl = _relevant_glossary(glossary, batch_items)
    gl_block = (
        "【本批涉及的专有名词术语表】\n" + json.dumps(rel_gl, ensure_ascii=False)
        if rel_gl
        else "【专有名词术语表】\n（无特殊匹配项，按漫威官方惯用译名翻译）"
    )
    ctx_lines = [str(line).strip() for line in (prev_context or []) if str(line).strip()]
    ctx_block = (
        "\n\n【前文剧情参考（仅用于理解上文语境，切勿翻译或输出到 JSON 中）】\n"
        + "\n".join(f"- {line}" for line in ctx_lines)
        if ctx_lines
        else ""
    )
    items_json = json.dumps(batch_items, ensure_ascii=False, indent=2)
    return f"{gl_block}{ctx_block}\n\n【待翻译台词列表（按剧情顺序）】\n{items_json}\n\n请严格返回 JSON 对象 {{\"id\": \"中文译文\"}}："


def _call_openai_compatible(cfg: TranslatorConfig, system_prompt: str, user_prompt: str) -> str:
    api_key = cfg.resolve_api_key()
    if not api_key:
        raise RuntimeError(
            "Missing API key for openai_compatible provider. Set openai_api_key in config.yaml "
            "or set COMIC_TL_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY."
        )
    url = cfg.openai_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "opencode.ai" in cfg.openai_base_url:
        headers["x-opencode-session"] = "comic-translator-batch"
    payload: dict[str, Any] = {
        "model": cfg.openai_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if cfg.openai_reasoning_effort:
        payload["reasoning_effort"] = cfg.openai_reasoning_effort
    with httpx.Client(timeout=float(getattr(cfg, "timeout_s", 60.0))) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_ollama(cfg: TranslatorConfig, system_prompt: str, user_prompt: str) -> str:
    url = cfg.ollama_base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.ollama_model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["message"]["content"]


def _translate_chunk(
    chunk: list[dict[str, str]],
    glossary: dict[str, str] | GlossaryResolver,
    cfg: TranslatorConfig,
    qwen_vl: SharedQwenVL | None = None,
    prev_context: list[str] | None = None,
) -> dict[str, str]:
    ctx_n = max(0, int(getattr(cfg, "context_window", 4)))
    base_ctx = [str(line).strip() for line in (prev_context or []) if str(line).strip()] if ctx_n > 0 else []
    full_texts = base_ctx + [it["text"] for it in chunk]
    item_offset = {it["id"]: len(base_ctx) + idx for idx, it in enumerate(chunk)}
    target_ids = set(item_offset.keys())

    def _ctx_before(item_id: str) -> list[str]:
        if ctx_n <= 0 or item_id not in item_offset:
            return []
        end = item_offset[item_id]
        return full_texts[max(0, end - ctx_n) : end]

    user_prompt = _build_user_prompt(chunk, glossary, prev_context=base_ctx)

    def _invoke(u_prompt: str) -> str:
        if cfg.provider == "openai_compatible":
            return _call_openai_compatible(cfg, SYSTEM_PROMPT, u_prompt)
        if cfg.provider == "ollama":
            return _call_ollama(cfg, SYSTEM_PROMPT, u_prompt)
        if qwen_vl is None:
            raise RuntimeError("local_hf translator requires SharedQwenVL instance")
        return qwen_vl.generate_text(SYSTEM_PROMPT, u_prompt, max_new_tokens=4096)

    translated: dict[str, str] = {}
    pending = list(chunk)

    for attempt in range(cfg.max_retries + 1):
        if not pending:
            break
        prompt = (
            _build_user_prompt(pending, glossary, prev_context=_ctx_before(pending[0]["id"]))
            if attempt > 0
            else user_prompt
        )
        try:
            raw = _invoke(prompt)
            parsed = _extract_json_dict(raw)
            for k, v in parsed.items():
                if k in target_ids and v:
                    translated[k] = v
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 402):
                raise RuntimeError(f"Fatal API auth/balance error ({exc.response.status_code}): {exc.response.text[:300]}") from exc
            if attempt == cfg.max_retries:
                print(f"  [translator warning] chunk parse failed on final attempt: {exc}")
        except RuntimeError as exc:
            msg = str(exc)
            if "Missing API key" in msg or "Fatal API auth/balance error" in msg:
                raise
            if attempt == cfg.max_retries:
                print(f"  [translator warning] chunk parse failed on final attempt: {exc}")
        except Exception as exc:
            if attempt == cfg.max_retries:
                print(f"  [translator warning] chunk parse failed on final attempt: {exc}")
        pending = [it for it in chunk if it["id"] not in translated]

    # Binary-split retry: avoid falling back to 50 serial 1-by-1 calls when a chunk times out or breaks JSON
    if pending and len(pending) > 4:
        mid = len(pending) // 2
        halves = [pending[:mid], pending[mid:]]
        if cfg.provider == "openai_compatible" and int(cfg.concurrency) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as sub_ex:
                for sub_res in sub_ex.map(
                    lambda h: _translate_chunk(
                        h,
                        glossary,
                        cfg,
                        qwen_vl=qwen_vl,
                        prev_context=_ctx_before(h[0]["id"]),
                    ),
                    halves,
                ):
                    translated.update(sub_res)
        else:
            for h in halves:
                translated.update(
                    _translate_chunk(
                        h,
                        glossary,
                        cfg,
                        qwen_vl=qwen_vl,
                        prev_context=_ctx_before(h[0]["id"]),
                    )
                )
        return translated

    # Final fallback: per-item (concurrent for API providers) if a tiny slice still failed
    def _fallback_one(it: dict[str, str]) -> tuple[str, str]:
        try:
            raw = _invoke(_build_user_prompt([it], glossary, prev_context=_ctx_before(it["id"])))
            parsed = _extract_json_dict(raw)
            return it["id"], parsed.get(it["id"], it["text"])
        except RuntimeError as exc:
            msg = str(exc)
            if "Missing API key" in msg or "Fatal API auth/balance error" in msg:
                raise
            return it["id"], it["text"]
        except Exception:
            return it["id"], it["text"]

    if pending and cfg.provider == "openai_compatible" and len(pending) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(pending))) as fb_ex:
            for k, v in fb_ex.map(_fallback_one, pending):
                translated[k] = v
    else:
        for it in pending:
            k, v = _fallback_one(it)
            translated[k] = v

    return translated


def translate_pages(
    pages_ocr: list[dict[str, Any]],
    glossary: dict[str, str] | GlossaryResolver,
    cfg: TranslatorConfig,
    qwen_vl: SharedQwenVL | None = None,
    glossary_report_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Batch-translate all OCR blocks in an issue while preserving full dialogue continuity."""
    all_items: list[dict[str, str]] = []
    for p in pages_ocr:
        for blk in p.get("blocks", []):
            en = blk.get("en", "").strip()
            if en:
                all_items.append({"id": blk["id"], "text": en})

    if not all_items:
        return pages_ocr

    if cfg.provider == "openai_compatible" and not cfg.resolve_api_key():
        raise RuntimeError(
            "Missing API key for openai_compatible provider. Set openai_api_key in config.yaml "
            "or set COMIC_TL_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY."
        )

    resolver = glossary if isinstance(glossary, GlossaryResolver) else GlossaryResolver(local_glossary=glossary)
    summary = resolver.prepare_issue([it["text"] for it in all_items])
    print(
        f"[4. 翻译] 术语库已就绪: 匹配 {summary['marvel_matched']} 条漫威词 + "
        f"{summary['local_matched']} 条本地词（总库 {summary['marvel_loaded']} 条）"
    )
    if glossary_report_path is not None:
        rp = Path(glossary_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    chunk_size = max(1, cfg.chunk_size)
    workers = max(1, int(cfg.concurrency)) if cfg.provider == "openai_compatible" else 1
    if cfg.provider == "openai_compatible" and workers == 1:
        # Single-request cloud mode handles larger batches to maximize context & minimize overhead
        chunk_size = max(chunk_size, 120)

    ctx_n = max(0, int(getattr(cfg, "context_window", 4)))
    chunk_specs: list[tuple[list[dict[str, str]], list[str]]] = [
        (
            all_items[i : i + chunk_size],
            [it["text"] for it in all_items[max(0, i - ctx_n) : i]] if ctx_n > 0 else [],
        )
        for i in range(0, len(all_items), chunk_size)
    ]
    id_to_zh: dict[str, str] = {}
    if workers > 1 and len(chunk_specs) > 1:
        print(
            f"[4. 翻译] 开始翻译 {len(all_items)} 条台词 / {len(chunk_specs)} 批 "
            f"（模型 {cfg.openai_model}，{workers} 并发，上文参考 {ctx_n} 条）",
            flush=True,
        )
        t_start = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_translate_chunk, ch, resolver, cfg, qwen_vl=None, prev_context=prev_ctx)
                for ch, prev_ctx in chunk_specs
            ]
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                id_to_zh.update(fut.result())
                if done_i % 5 == 0 or done_i == len(chunk_specs):
                    print(f"  [4. 翻译] 进度 {done_i}/{len(chunk_specs)} 批完成 ({time.time() - t_start:.1f}s)", flush=True)
    else:
        for ch, prev_ctx in chunk_specs:
            id_to_zh.update(_translate_chunk(ch, resolver, cfg, qwen_vl=qwen_vl, prev_context=prev_ctx))

    out_pages: list[dict[str, Any]] = []
    for p in pages_ocr:
        new_blocks = []
        for blk in p.get("blocks", []):
            en = blk.get("en", "")
            zh = sanitize_translation(id_to_zh.get(blk["id"], en), en)
            new_blocks.append({**blk, "zh": zh})
        out_pages.append({**p, "blocks": new_blocks})
    return out_pages
