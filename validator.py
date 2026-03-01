"""
validator.py — Anti-Hallucination Validator
─────────────────────────────────────────────
Extracts and validates the JSON output from the LLM using 5 different
strategies, then filters section IDs against a whitelist.
"""

import json
import re
from typing import Dict, List, Optional

# ── Whitelisted CCPA section IDs ──────────────────────────────────────────────
VALID_SECTIONS = {
    "Section 1798.100",
    "Section 1798.105",
    "Section 1798.106",
    "Section 1798.110",
    "Section 1798.115",
    "Section 1798.120",
    "Section 1798.121",
    "Section 1798.125",
    "Section 1798.130",
    "Section 1798.135",
    "Section 1798.140",
    "Section 1798.145",
    "Section 1798.150",
}


def _fix_articles(articles: list) -> List[str]:
    """Normalise and whitelist-filter article strings."""
    out = []
    for a in articles:
        if not isinstance(a, str):
            continue
        a = a.strip()
        # Normalise: "1798.100" → "Section 1798.100"
        if re.match(r"^1798\.\d+", a):
            a = "Section " + a
        # Normalise: "section 1798.100" → "Section 1798.100"
        a = re.sub(r"(?i)^section\s+", "Section ", a)
        if a in VALID_SECTIONS:
            out.append(a)
    return out


def _extract_json(text: str) -> Optional[Dict]:
    """
    Try 5 strategies to extract a valid {harmful, articles} dict from text.
    Returns None if all strategies fail.
    """
    text = text.strip()

    # Strategy 1 — direct parse of the whole text
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "harmful" in obj:
            return obj
    except Exception:
        pass

    # Strategy 2 — find first {...} block and parse it
    brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            obj = json.loads(brace_match.group())
            if isinstance(obj, dict) and "harmful" in obj:
                return obj
        except Exception:
            pass

    # Strategy 3 — greedy {...} across newlines
    brace_match2 = re.search(r"\{.*?\}", text, re.DOTALL)
    if brace_match2:
        try:
            obj = json.loads(brace_match2.group())
            if isinstance(obj, dict) and "harmful" in obj:
                return obj
        except Exception:
            pass

    # Strategy 4 — extract harmful + articles with regex
    harmful_match  = re.search(r'"harmful"\s*:\s*(true|false)', text, re.IGNORECASE)
    articles_match = re.search(r'"articles"\s*:\s*(\[[^\]]*\])', text, re.DOTALL)
    if harmful_match:
        harmful = harmful_match.group(1).lower() == "true"
        articles = []
        if articles_match:
            try:
                articles = json.loads(articles_match.group(1))
            except Exception:
                pass
        return {"harmful": harmful, "articles": articles}

    # Strategy 5 — look for section IDs in text, infer harmful from presence
    sections_found = re.findall(r"(?:Section\s+)?1798\.\d+(?:\.\d+)?", text)
    if sections_found:
        normalised = ["Section " + s if not s.startswith("Section") else s
                      for s in sections_found]
        return {"harmful": True, "articles": normalised}

    return None


def validate_and_clean(raw: str) -> Optional[Dict]:
    """
    Parse the LLM's raw string output into a validated {harmful, articles} dict.
    Returns None if parsing fails completely (triggers a retry).
    """
    if not raw or not raw.strip():
        return None

    obj = _extract_json(raw)
    if obj is None:
        return None

    # Coerce harmful to bool
    harmful_raw = obj.get("harmful", False)
    if isinstance(harmful_raw, str):
        harmful = harmful_raw.lower() == "true"
    else:
        harmful = bool(harmful_raw)

    # Whitelist-filter articles
    raw_articles = obj.get("articles", [])
    if not isinstance(raw_articles, list):
        raw_articles = []
    articles = _fix_articles(raw_articles)

    # Consistency check: harmful=true requires at least one valid article
    if harmful and not articles:
        return None   # retry — LLM likely hallucinated an unknown section

    # Consistency check: harmful=false must have empty articles
    if not harmful:
        articles = []

    return {"harmful": harmful, "articles": articles}
