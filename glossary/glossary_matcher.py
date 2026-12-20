# -*- coding: utf-8 -*-
"""Marvel glossary matcher: find glossary terms in English comic text and build prompt hints.

Examples:
    python glossary_matcher.py "SPIDER-MAN! Doctor Octopus has the Cosmic Cube!"
    python glossary_matcher.py --script path/to/script.json
    python glossary_matcher.py --lookup "Spider-Man"
    python glossary_matcher.py --stats

Library use (e.g. from comic_localize.py):
    from glossary_matcher import build_prompt_hint, find_matches, load_glossary
    hint = build_prompt_hint([block["en"] for block in blocks])
"""
import argparse
import json
import os
import re
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_JSON = os.path.join(HERE, "marvel_glossary.json")

# Words that are ordinary English words as well as glossary headwords. They are
# skipped in automatic prompt hints (use --include-ambiguous or --lookup to force).
# This only affects auto-hints; lookup and full glossary data are untouched.
AMBIGUOUS_HEADWORDS = {
    # cosmic / concepts / powers
    "death", "infinity", "eternity", "destiny", "set", "sin", "champion",
    "gardener", "runner", "collector", "leader", "destroyer", "executioner",
    # common nouns also used as codenames
    "angel", "beast", "vision", "storm", "crystal", "spectrum", "bishop",
    "cloak", "dagger", "silk", "toxin", "sleeper", "riot", "scream",
    "domino", "forge", "havok", "sprite", "mystique",
    # animal / object villain names
    "rhino", "vulture", "lizard", "sandman", "electro", "toad", "blob", "pyro",
    "chameleon", "scorpion", "jackal", "owl", "hammerhead", "tombstone", "shocker",
    # phrases that are also ordinary English
    "the thing", "the hood", "the five", "the hand", "the vault", "the peak",
    "the raft", "the maker", "the great ring", "the chaste",
    # publishing terms that double as ordinary words
    "issue", "cover", "panel", "event", "annual", "spread", "plot", "script",
    "editor", "writer", "lettering", "gutter", "caption", "imprint", "one-shot",
    "limited series", "ongoing series", "variant cover", "cover artist", "sound effect",
    "modern age", "golden age", "silver age", "bronze age",
}
# Aliases that are too generic to auto-suggest.
AMBIGUOUS_ALIASES = {
    "cap", "rocket", "banner", "eros", "photon", "black dwarf", "leader", "buck",
    "doc", "kid", "tiger", "prince", "king", "queen", "red", "blue", "shield",
}

_WS = re.compile(r"\s+")


def _norm(s):
    """Normalize a surface string for dictionary lookup (case, curly apostrophes, dashes, spaces)."""
    s = s.strip().lower().replace("\u2019", "'").replace("\u2018", "'")
    for dash in "\u2010\u2011\u2012\u2013\u2014":
        s = s.replace(dash, "-")
    return _WS.sub(" ", s).strip()


def load_glossary(path=None):
    """Return the glossary dict: {name, version, count, categories, entries}."""
    path = path or os.environ.get("MARVEL_GLOSSARY_JSON") or DEFAULT_JSON
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _term_regex(term):
    """Build a tolerant regex for an English term (apostrophes, hyphens, spaces)."""
    t = term.strip().replace("\u2019", "'")
    out = []
    for ch in t:
        if ch == "'":
            out.append("['\u2019]")
        elif ch == " ":
            out.append(r"\s+")
        elif ch == "-":
            out.append(r"[-\u2010\u2011\u2012\u2013]")
        elif ch == "&":
            out.append("(?:&|and)")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def _compile(terms):
    parts = []
    lookup = {}
    for term in terms:
        key = _WS.sub(" ", term.strip().lower())
        if not key:
            continue
        lookup[key] = term
        parts.append(_term_regex(term))
    if not parts:
        return None, lookup
    # longest first so that "Doctor Strange" wins over shorter overlapping terms
    parts.sort(key=len, reverse=True)
    rx = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(parts) + r")(?![A-Za-z0-9])", re.IGNORECASE)
    return rx, lookup


def find_matches(text_or_texts, glossary=None, min_priority=3, include_ambiguous=False, max_terms=80):
    """Find glossary entries occurring in the given text(s).

    Returns a list of dicts: {entry, surface, pos, via_alias}, ordered by first appearance.
    Dedicated headword matches win over alias matches for the same entry.
    """
    if glossary is None:
        glossary = load_glossary()
    entries = glossary["entries"] if isinstance(glossary, dict) else glossary
    if isinstance(text_or_texts, (list, tuple)):
        text = "\n".join(str(t) for t in text_or_texts)
    else:
        text = str(text_or_texts or "")
    if not text.strip():
        return []

    headword_keys = {}
    for e in entries:
        headword_keys[_norm(e["en"])] = e

    hits = OrderedDict()  # entry id -> hit

    def allowed(e):
        if e["priority"] > min_priority:
            return False
        if not include_ambiguous and _norm(e["en"]) in AMBIGUOUS_HEADWORDS:
            return False
        return True

    # 1) headwords
    eligible = [e for e in entries if allowed(e)]
    rx, _ = _compile([e["en"] for e in eligible])
    if rx is not None:
        owner = {_norm(e["en"]): e for e in eligible}
        for m in rx.finditer(text):
            e = owner.get(_norm(m.group(0)))
            if e is None:
                continue
            prev = hits.get(e["id"])
            if prev is None:
                hits[e["id"]] = {"entry": e, "surface": m.group(0), "pos": m.start(), "end": m.end(), "via_alias": False}
            elif m.start() < prev["pos"]:
                prev["pos"], prev["end"] = m.start(), m.end()

    # 2) aliases (skipped if alias is itself a headword, or too generic)
    alias_set = set()
    for e in eligible:
        for a in e.get("aliases", []):
            k = _norm(a)
            if not k or k in headword_keys or k in AMBIGUOUS_ALIASES:
                continue
            if not include_ambiguous and k in AMBIGUOUS_HEADWORDS:
                continue
            alias_set.add(a.strip())
    if alias_set:
        arx, _ = _compile(sorted(alias_set))
        if arx is not None:
            for m in arx.finditer(text):
                surface = m.group(0)
                key = _norm(surface)
                # resolve the alias to its entry (first entry in glossary order wins)
                for e in eligible:
                    if e["id"] in hits:
                        continue
                    if any(_norm(a) == key for a in e.get("aliases", [])):
                        hits[e["id"]] = {"entry": e, "surface": surface, "pos": m.start(), "end": m.end(), "via_alias": True}
                        break

    # drop hits that are wholly contained in a longer hit (e.g. Avengers inside Uncanny Avengers)
    all_hits = list(hits.values())
    filtered = []
    for h in all_hits:
        contained = False
        for other in all_hits:
            if other is h:
                continue
            if other["pos"] <= h["pos"] and other["end"] >= h["end"] and (other["end"] - other["pos"]) > (h["end"] - h["pos"]):
                contained = True
                break
        if not contained:
            filtered.append(h)

    result = sorted(filtered, key=lambda h: (h["pos"], h["entry"]["priority"]))
    if max_terms and len(result) > max_terms:
        # keep the most important terms (lowest priority number) while preserving order
        keep = sorted(result, key=lambda h: (h["entry"]["priority"], h["pos"]))[:max_terms]
        keep_ids = {h["entry"]["id"] for h in keep}
        result = [h for h in result if h["entry"]["id"] in keep_ids]
    return result


def build_prompt_hint(text_or_texts, glossary=None, min_priority=3, max_terms=80, include_ambiguous=False):
    """Return a compact Chinese prompt block like 'Spider-Man=蜘蛛侠；...' or ''."""
    matches = find_matches(text_or_texts, glossary=glossary, min_priority=min_priority,
                           include_ambiguous=include_ambiguous, max_terms=max_terms)
    if not matches:
        return ""
    pairs = []
    seen = set()
    for h in matches:
        e = h["entry"]
        if e["id"] in seen:
            continue
        seen.add(e["id"])
        pairs.append(f"{e['en']}={e['zh']}")
    return "【漫威术语库参考（优先采用以下译名，保持全篇一致）】" + "；".join(pairs)


def lookup(query, glossary=None, limit=20):
    """Search headwords / aliases / Chinese names; returns matching entries."""
    if glossary is None:
        glossary = load_glossary()
    entries = glossary["entries"] if isinstance(glossary, dict) else glossary
    q = query.strip().lower()
    scored = []
    for e in entries:
        hay = [e["en"].lower(), e["zh"].lower()] + [a.lower() for a in e.get("aliases", [])] + \
              [a.lower() for a in e.get("alt_zh", [])]
        score = 0
        if e["en"].lower() == q:
            score = 100
        elif q in [a.lower() for a in e.get("aliases", [])]:
            score = 90
        elif e["zh"].lower() == q:
            score = 85
        elif any(q in h for h in hay):
            score = 50
        if score:
            scored.append((score, e["priority"], e["id"], e))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [t[3] for t in scored[:limit]]


def _print_entry(e, show_note=True):
    alt = "；".join(e.get("alt_zh", []))
    line = f"[{e['id']}] {e['en']} = {e['zh']}"
    if alt:
        line += f"  （其他常见译法：{alt}）"
    line += f"  [{e['category']} / P{e['priority']}]"
    print(line)
    if show_note and e.get("note"):
        print("     备注：" + e["note"])


def _load_script_texts(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    texts = []
    if isinstance(data, dict) and "pages" in data:
        for pg in data["pages"]:
            for b in pg.get("blocks", []):
                if b.get("en"):
                    texts.append(b["en"])
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "en" in item:
                texts.append(item["en"])
            elif isinstance(item, str):
                texts.append(item)
    else:
        texts = [json.dumps(data, ensure_ascii=False)]
    return texts


def main():
    ap = argparse.ArgumentParser(description="Match Marvel glossary terms in English text.")
    ap.add_argument("text", nargs="?", help="English text to scan (or use --script)")
    ap.add_argument("--script", help="script.json (comic_localize) or JSON list to scan")
    ap.add_argument("--lookup", help="look up a term (English or Chinese)")
    ap.add_argument("--include-ambiguous", action="store_true", help="also match ordinary-word headwords")
    ap.add_argument("--min-priority", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--max-terms", type=int, default=80)
    ap.add_argument("--hint-only", action="store_true", help="print only the prompt hint block")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--stats", action="store_true", help="print glossary statistics")
    ap.add_argument("--glossary", default=None, help="path to marvel_glossary.json")
    args = ap.parse_args()

    g = load_glossary(args.glossary)
    entries = g["entries"] if isinstance(g, dict) else g

    if args.stats:
        from collections import Counter
        print(f"glossary: {g.get('name')} v{g.get('version')} ({g.get('count')} entries)")
        print("by category:", dict(Counter(e["category"] for e in entries)))
        print("by priority:", dict(sorted(Counter(e["priority"] for e in entries).items())))
        return

    if args.lookup:
        res = lookup(args.lookup, g)
        if not res:
            print("no match:", args.lookup)
        for e in res:
            _print_entry(e)
        return

    if args.script:
        texts = _load_script_texts(args.script)
    elif args.text:
        texts = [args.text]
    else:
        ap.error("provide TEXT, --script, --lookup or --stats")
        return

    if args.hint_only:
        print(build_prompt_hint(texts, g, min_priority=args.min_priority,
                                max_terms=args.max_terms, include_ambiguous=args.include_ambiguous))
        return

    matches = find_matches(texts, g, min_priority=args.min_priority,
                           include_ambiguous=args.include_ambiguous, max_terms=args.max_terms)
    if args.json:
        payload = {
            "hint": build_prompt_hint(texts, g, min_priority=args.min_priority,
                                      max_terms=args.max_terms, include_ambiguous=args.include_ambiguous),
            "matches": [
                {"id": h["entry"]["id"], "en": h["entry"]["en"], "zh": h["entry"]["zh"],
                 "category": h["entry"]["category"], "priority": h["entry"]["priority"],
                 "surface": h["surface"], "via_alias": h["via_alias"], "pos": h["pos"]}
                for h in matches
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return

    print(f"matched {len(matches)} terms:\n")
    for h in matches:
        e = h["entry"]
        extra = f"  ← “{h['surface']}”" if h["via_alias"] else ""
        print(f"  [{e['id']}] {e['en']} = {e['zh']}  [{e['category']} / P{e['priority']}]{extra}")
    hint = build_prompt_hint(texts, g, min_priority=args.min_priority,
                             max_terms=args.max_terms, include_ambiguous=args.include_ambiguous)
    if hint:
        print("\n--- prompt hint ---\n" + hint)
    else:
        print("\n(no hint generated)")


if __name__ == "__main__":
    main()
