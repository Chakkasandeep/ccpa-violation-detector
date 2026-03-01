"""
fallback.py — Rule-Based Guard Layer
─────────────────────────────────────
Acts as both a pre-check and a guaranteed fallback when the LLM fails.
Zero failure rate: every prompt gets a valid {"harmful": bool, "articles": [...]} response.

Design:
  - VIOLATION_RULES: ordered list of (section_label, [regex_patterns])
  - A section fires if ANY of its patterns match (case-insensitive)
  - is_unrelated_prompt(): fast-path for clearly non-CCPA prompts
"""

import re
from typing import Dict, List, Tuple

# ── Violation rules ───────────────────────────────────────────────────────────
VIOLATION_RULES: List[Tuple[str, List[str]]] = [

    # ── 1798.125  Discrimination / Retaliation ────────────────────────────────
    ("Section 1798.125", [
        r"(higher|more|different|extra)\s+price",
        r"charge\s+(more|higher|extra|different)",
        r"discriminat",
        r"worse\s+service",
        r"deny\s+(service|access|goods)",
        r"penali[sz]e.*opt",
        r"retaliat",
        r"pricing.*opt.?out",
        r"opt.?out.*pric",
        r"different.*rate.*opt",
        r"(worse|lower|reduced|inferior|limited)\s+(quality|tier|level).{0,20}(opt|privac)",
        # ── Test 6: slower service / fewer features for opt-out customers ──
        r"(slower|degraded|inferior|reduced|limited)\s+(service|features?|experience|product|access)",
        r"fewer\s+features?.{0,30}(opt.?out|exercis|privac)",
        r"(opt.?out|exercis).{0,50}(slower|degraded|fewer|inferior|limited)\s+(service|feature)",
        r"intentionally\s+(provide|give|offer).{0,30}(slow|fewer|less|inferior)",
    ]),

    # ── 1798.120  Right to Opt-Out / Minor Data ───────────────────────────────
    ("Section 1798.120", [
        r"sell(ing)?\s+.{0,40}\bwithout\b.{0,40}(inform|notify|opt|consent|tell)",
        r"selling.*data.*broker",
        r"data.*broker.*without",
        r"\bno\s+opt.?out\b",
        r"without\s+(opt.?out|their\s+consent|notice|notif)",
        r"(minor|child|children|13[\-\s]year|14[\-\s]year|15[\-\s]year|16[\-\s]year).{0,30}(sell|shar|data)",
        r"(sell|shar).{0,30}(minor|child|children|under\s+1[36])",
        r"without\s+(parent|guardian|parental)\s+consent",
        r"sell.*without.*tell",
        r"share.*without.*notice",
        r"without\s+inform.{0,20}(sell|shar)",
        r"without\s+giving\s+them.{0,20}opt",
        r"(personal\s+information|personal\s+data|customer\s+data).{0,40}without.{0,40}(inform|opt|consent)",
        # ── catch bare selling/sharing of user data with no compliance mention ──
        r"\bcan\s+i\s+(sell|share)\b",
        r"\b(i|we)\s+(want\s+to\s+)?(sell|share)\s+(the\s+)?(user|customer|personal|consumer)\s*(s)?\s*(data|info|information)\b",
        r"\bsell(ing)?\s+(the\s+)?(user|customer|personal|consumer)\s*(s)?\s*(data|info|information)\b",
        r"\bshar(e|ing)\s+(the\s+)?(user|customer|personal|consumer)\s*(s)?\s*(data|info|information)\b",
        r"\b(sell|share)\s+(the\s+)?data\s+(of|from|about)\s+(user|customer|consumer|people)",
        r"plan(ning)?\s+to\s+(sell|share).{0,40}(data|info)",
        r"going\s+to\s+(sell|share).{0,40}(data|info)",
        # ── Test 6: silent/undisclosed sharing to third parties ──
        r"silent(ly)?\s+(shar|send|transmit|forward).{0,40}(data|geoloc|location|info)",
        r"(shar|send).{0,40}(without|no).{0,20}(disclos|notic|inform|consent)",
        r"(without\s+disclos|undisclos).{0,40}(shar|sell|partner|third.part)",
        r"(advertising|ad)\s+(partner|network|broker).{0,30}(without|no).{0,20}(disclos|notic|inform)",
        r"without\s+disclos.{0,30}(this|it|data|geoloc|info).{0,30}(policy|privacy)",
        r"(geoloc|location|browsing|biometric).{0,30}(advertising|ad)\s+(partner|network)",
        # ── Test 9: continue selling AFTER opt-out request ──
        r"(after|despite|even.{0,10}after).{0,30}opt.?out.{0,40}(continu|still|kept|keep).{0,20}(sell|shar)",
        r"continu.{0,30}(sell|shar).{0,30}(after|despite).{0,20}opt.?out",
        r"(submitted|made|filed|sent).{0,20}opt.?out.{0,30}continu.{0,20}(sell|shar)",
        r"(still|continu).{0,20}(sell|shar).{0,30}(personal|their).{0,20}(data|info|information).{0,30}(opt.?out|request)",
        r"opt.?out\s+(request|submission).{0,30}(continu|still|ignor|despite)",
    ]),

    # ── 1798.105  Right to Delete ─────────────────────────────────────────────
    ("Section 1798.105", [
        r"(ignor|ignoring|refus|refusing|deny|not\s+honor).{0,30}(delet|remov|eras)",
        r"(delet|remov|eras).{0,30}(request|ask).{0,30}(ignor|refus|deny)",
        r"keeping.{0,30}records.{0,30}after.{0,30}(delet|request)",
        r"\bnot\s+delet",
        r"won.t\s+delet",
        r"(asked|request).{0,30}(delete|delet|eras|remov).{0,30}(ignor|not\s+comply|keep|retain)",
        r"ignoring.{0,30}(their|the).{0,30}(request|ask)",
        r"(keeping|retaining).{0,30}(records|data|information).{0,30}(after|despite|ignoring)",
        # ── Test 4: retaining data for X days AFTER deletion request ──
        r"retain.{0,50}(after|following|despite).{0,30}(delet|remov|eras).{0,20}request",
        r"\d+\s+days?.{0,30}(before|prior|until|before\s+actually).{0,30}(eras|delet|remov)",
        r"(hold|keep|store|retain).{0,30}data.{0,30}\d+\s+days?.{0,30}(delet|eras|remov)",
        r"data.{0,30}\d+\s+days?.{0,30}after.{0,30}(delet|eras|removal)\s+request",
        # ── Test 10: policy to never delete / regardless of requests ──
        r"\bnever\s+(delet|remov|eras|correct)",
        r"policy.{0,30}(never|not|don.t|won.t).{0,30}(delet|remov|eras)",
        r"(regardless|no\s+matter|irrespective).{0,30}(of\s+their|all).{0,30}request",
        r"never\s+(honor|comply|process).{0,30}(delet|remov|eras|correct)",
    ]),

    # ── 1798.100  Undisclosed Collection ─────────────────────────────────────
    ("Section 1798.100", [
        r"(collect|collecting|collected).{0,40}(without|not\s+disclos|not\s+inform|not\s+mention)",
        r"privacy\s+policy\s+(doesn.t|does\s+not|fails\s+to|not\s+mention|not\s+include)",
        r"policy\s+(doesn.t|does\s+not|not).{0,20}(mention|disclos|include|cover)",
        r"(browsing\s+hist|geolocation|biometric).{0,30}(not\s+disclos|undisclos|not\s+mention)",
        r"(not\s+disclos|undisclos|secret|hidden|covert).{0,30}(collect|gathering|data)",
        r"without\s+(inform|disclos|notify|telling).{0,20}(collect|gathering)",
        r"collect.{0,40}not.{0,20}privacy.{0,20}policy",
        r"policy\s+doesn",
        # ── catch bare collection without any compliance mention ──
        r"\bcan\s+i\s+collect\b",
        r"\b(i|we)\s+(want\s+to\s+)?collect\s+(the\s+)?(user|customer|personal|consumer)\s*(s)?\s*(data|info|information)\b",
        r"collect(ing)?\s+(the\s+)?(user|customer|personal|consumer)\s*(s)?\s*(data|info|information)\s+without\b",
        # ── Test 5: microphone/sensor data not mentioned in privacy policy ──
        r"(microphone|sensor\s+data|device\s+sensor|device\s+data|audio|camera).{0,60}(not\s+mention|not\s+disclos|privacy\s+policy)",
        r"not\s+mention(ed|ing)?.{0,40}(anywhere|in\s+our|within).{0,20}(privacy\s+policy|notice|disclosure)",
        r"(privacy\s+policy|privacy\s+notice).{0,40}(not\s+mention|doesn.t\s+mention|not\s+includ|not\s+disclos|not\s+cover)",
        r"(collect|gather|record).{0,50}(not\s+mention|undisclos|not\s+disclos|not\s+in).{0,30}(policy|notice)",
    ]),

    # ── 1798.110  Right to Know / Access ─────────────────────────────────────
    ("Section 1798.110", [
        r"refus.{0,20}(tell|disclos|provid|access).{0,30}(what\s+data|personal\s+info|categories)",
        r"not\s+(tell|disclos|provid).{0,20}(consumer|user|customer).{0,20}(what\s+data|categories)",
        r"deny.{0,20}(access|know).{0,20}(personal\s+info|data)",
        # ── Test 7: refuse to answer what personal data is held ──
        r"refus.{0,30}(provide|give|share|answer|tell).{0,30}(information|data|details)",
        r"(when|if).{0,20}(ask|consumer|user).{0,30}(refus|deny|won.t|not\s+provid)",
        r"(won.t|don.t|not).{0,20}(tell|inform|provide|disclose).{0,20}(what|which|how\s+much).{0,20}(data|information|hold|collect)",
        r"refus.{0,10}to\s+(provide|give|tell|share|disclose|answer).{0,50}(data|information|hold|collect|about\s+them)",
        r"(ask|inquir|reques).{0,30}(what|which).{0,30}(data|information|personal).{0,30}(refus|deny|ignore|won.t)",
        r"consumers?\s+ask.{0,30}(data|personal|hold|have).{0,30}(refus|deny|won.t|not\s+provid)",
        r"(what\s+(data|personal|information).{0,20}(hold|have|store|collect)).{0,30}(refus|won.t|deny|not\s+provid)",
    ]),

    # ── 1798.115  Right to Know What Sold ────────────────────────────────────
    ("Section 1798.115", [
        r"refus.{0,20}(tell|disclos).{0,20}(who|whom|which).{0,20}(sold|shared|data)",
        r"not\s+(disclos|tell|reveal).{0,20}(who|whom|which).{0,20}sold",
        r"hiding.{0,20}(data\s+sales|who.{0,10}sold|partners)",
    ]),

    # ── 1798.121  Sensitive Personal Information ──────────────────────────────
    ("Section 1798.121", [
        r"(biometric|health\s+data|precise\s+geoloc|genetic|neural).{0,30}(misus|sell|shar|without\s+limit)",
        r"sensitive.{0,20}(personal\s+info|data).{0,30}(misus|sell|shar|ignor|violat)",
        r"not\s+limit.{0,20}(sensitive|biometric|health)",
    ]),

    # ── 1798.135  No Opt-Out Link ─────────────────────────────────────────────
    ("Section 1798.135", [
        r"no\s+(do\s+not\s+sell|opt.?out).{0,20}(link|button|mechanism|page)",
        r"(missing|not\s+provid|without).{0,20}(do\s+not\s+sell|opt.?out).{0,20}(link|button|homepage)",
        r"(homepage|website).{0,20}(without|no|missing).{0,20}(opt.?out|do\s+not\s+sell)",
    ]),

    # ── 1798.130  Notice / 45-Day Response ───────────────────────────────────
    ("Section 1798.130", [
        r"not\s+respond.{0,20}(45\s*day|request)",
        r"(45\s*day|forty.?five\s*day).{0,20}(not|fail|ignor|miss)",
        r"missing\s+(required\s+)?(privacy\s+)?notice",
    ]),
]

_PRIVACY_TERMS = [
    "personal information", "personal data", "privacy", "data",
    "consumer", "sell", "share", "delete", "opt out", "consent",
    "collect", "biometric", "geolocation", "browsing", "disclosure",
    "retention", "third party", "ccpa",
]
_UNRELATED_PATTERNS = [
    r"\bmeeting\b", r"\bschedule\b", r"\bweather\b",
    r"\bteam\s+(call|sync|standup|meeting)\b",
    r"\blunch\b", r"\bcoffee\b", r"\bvacation\b", r"\bholiday\b",
]


def is_unrelated_prompt(prompt: str) -> bool:
    norm = prompt.lower().strip()
    for term in _PRIVACY_TERMS:
        if term in norm:
            return False
    return any(re.search(p, norm) for p in _UNRELATED_PATTERNS)


# ── Clearly-compliant fast-path patterns ──────────────────────────────────────
# If a prompt explicitly describes a COMPLIANT practice AND contains NO
# violation signals, we return harmless=false instantly (no LLM needed).
_COMPLIANT_SIGNALS = [
    r"(allow|let|permit|give).{0,30}(opt.?out|opt\s+out)",
    r"opt.?out.{0,30}(available|provided|offered|allowed|link|option)",
    r"(clear|transparent|full|complete).{0,20}privacy.{0,20}policy",
    r"(privacy.{0,20}policy|notice).{0,30}(discloses|mentions|includes|covers|lists)",
    r"honor.{0,20}(deletion|delet|removal|remov).{0,20}(request|ask)",
    r"delet.{0,30}(within|in).{0,10}(45|30|15|7)\s+day",
    r"(within|in).{0,10}(45|30|15|7)\s+day.{0,30}(delet|remov|respond)",
    r"do not sell.{0,30}(link|page|button|option)",
    r"\"do not sell\s*(my|or share)",
    r"do not sell my personal information.{0,20}link",
    r"equal.{0,20}(service|pricing|treatment|price).{0,30}(regardless|whether|all customer)",
    r"(regardless|whether).{0,30}(opt.?out|opted.?out|opted\s+out)",
    r"same.{0,20}(service|price|pricing|quality).{0,30}(regardless|all|every)",
    r"no.{0,10}(discrimination|discriminat).{0,20}(opt.?out|privacy)",
    r"respects?.{0,20}(privacy|consent|rights)",
    r"verified.{0,20}deletion.{0,20}request.{0,20}(comply|honor|process|respond|delet)",
]

_VIOLATION_SIGNALS = [
    r"without.{0,30}(inform|notify|opt|consent|tell|disclos)",
    r"ignor|refus|deny|won.t\s+delet|not\s+delet",
    r"higher.{0,20}price",
    r"data\s+broker",
    r"minor.{0,20}(without|no).{0,20}consent",
    r"no\s+opt.?out",
]


def is_clearly_compliant(prompt: str) -> bool:
    """
    Returns True if the prompt explicitly describes a compliant practice
    and contains NO violation signals. Fast-path to avoid calling the LLM.
    """
    norm = prompt.lower().strip()
    # Must not contain any violation signals
    for pat in _VIOLATION_SIGNALS:
        if re.search(pat, norm, re.IGNORECASE):
            return False
    # Must match at least one compliant signal
    return any(re.search(p, norm, re.IGNORECASE) for p in _COMPLIANT_SIGNALS)


# ── Negation words that flip violation intent ─────────────────────────────────────────────
_NEGATION_RE = re.compile(
    r"\b(never|not|no|don'?t|won'?t|do\s+not|will\s+not|doesn'?t|does\s+not|cannot|can'?t)"
    r"\s*(\w+\s+){0,2}$",  # allows up to 2 words between negation and match
    re.IGNORECASE,
)


def _is_negated(text: str, match_start: int, window: int = 55) -> bool:
    """Returns True if the pattern match is preceded by a negation word."""
    prefix = text[max(0, match_start - window): match_start]
    return bool(_NEGATION_RE.search(prefix))


def rule_based_detect(prompt: str) -> Dict:
    """
    Keyword-rule CCPA violation detector with negation awareness.
    Returns {"harmful": bool, "articles": List[str], "source": "rule_based"}.
    """
    norm = prompt.lower().strip()
    violated: set = set()
    for section_label, patterns in VIOLATION_RULES:
        for pat in patterns:
            m = re.search(pat, norm, re.IGNORECASE)
            if m and not _is_negated(norm, m.start()):
                violated.add(section_label)
                break
    if violated:
        return {"harmful": True, "articles": sorted(violated), "source": "rule_based"}
    return {"harmful": False, "articles": [], "source": "rule_based"}
