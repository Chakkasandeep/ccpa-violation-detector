"""
pdf_parser.py
─────────────
Parses the CCPA statute PDF into per-section chunks using PyMuPDF.
Falls back to rich embedded metadata when PDF is unavailable.

Each chunk dict:
  section_id       e.g. "1798.120"
  section_label    e.g. "Section 1798.120"
  title            Human-readable title
  full_text        Raw statute text (up to 2000 chars)
  keywords         List[str] — for BM25 and embedding enrichment
  violation_triggers List[str] — LLM guidance on what constitutes a violation
"""

import re, os
from typing import List, Dict

# ── Per-section metadata ──────────────────────────────────────────────────────
SECTION_META: Dict[str, Dict] = {
    "1798.100": {
        "title": "General Duties of Businesses that Collect Personal Information",
        "keywords": ["collect", "disclosure", "inform", "privacy policy", "categories",
                     "purposes", "browsing history", "geolocation", "biometric", "sensitive"],
        "violation_triggers": [
            "collecting personal data without informing users",
            "not disclosing categories of data in privacy policy",
            "collecting browsing history or geolocation not mentioned in policy",
            "collecting biometric data without disclosure",
            "collecting beyond stated purposes",
        ],
    },
    "1798.105": {
        "title": "Right to Delete Personal Information",
        "keywords": ["delete", "deletion", "remove", "erase", "request", "verifiable", "45 days"],
        "violation_triggers": [
            "ignoring consumer deletion request",
            "refusing to delete personal data",
            "keeping records after verified deletion request",
            "not honoring deletion within 45 days",
        ],
    },
    "1798.106": {
        "title": "Right to Correct Inaccurate Personal Information",
        "keywords": ["correct", "correction", "inaccurate", "accurate", "fix", "update"],
        "violation_triggers": [
            "refusing to correct inaccurate personal information",
            "ignoring consumer correction request",
        ],
    },
    "1798.110": {
        "title": "Right to Know What Personal Information is Collected",
        "keywords": ["know", "access", "disclose", "categories", "sources", "right to know"],
        "violation_triggers": [
            "refusing to tell consumers what data is collected",
            "refusing access to personal information on request",
        ],
    },
    "1798.115": {
        "title": "Right to Know What Personal Information is Sold or Shared",
        "keywords": ["sold", "shared", "third party", "disclose", "categories sold"],
        "violation_triggers": [
            "not disclosing who data was sold to",
            "refusing to reveal data sharing partners",
        ],
    },
    "1798.120": {
        "title": "Right to Opt Out of Sale or Sharing of Personal Information",
        "keywords": ["opt out", "sell", "sale", "share", "third party", "minor",
                     "16", "13", "parental consent", "data broker"],
        "violation_triggers": [
            "selling personal data without opt-out option",
            "selling data of minors under 16 without required consent",
            "selling to data brokers without informing consumers",
            "children under 13 require parental consent for data sale",
            "ages 13-16 require consumer own consent for data sale",
            "sharing data with third parties without consumer notice",
            "continuing to sell data after consumer opted out",
        ],
    },
    "1798.121": {
        "title": "Right to Limit Use of Sensitive Personal Information",
        "keywords": ["sensitive", "biometric", "health", "geolocation", "genetic",
                     "limit", "restrict", "precise geolocation", "racial origin"],
        "violation_triggers": [
            "misusing sensitive personal information",
            "not limiting sensitive data use when consumer requests",
            "selling biometric or health data without restriction",
        ],
    },
    "1798.125": {
        "title": "Right of No Retaliation Following Opt Out",
        "keywords": ["discriminate", "retaliate", "price", "higher price", "different price",
                     "worse service", "deny service", "penalty", "non-discrimination"],
        "violation_triggers": [
            "charging higher price to consumers who opted out",
            "providing worse service to opt-out consumers",
            "discriminatory pricing based on privacy choices",
            "denying goods or services for exercising privacy rights",
            "retaliating against consumers who exercise CCPA rights",
        ],
    },
    "1798.130": {
        "title": "Notice, Disclosure, Correction and Deletion Requirements",
        "keywords": ["notice", "45 days", "respond", "toll-free", "privacy policy", "required notice"],
        "violation_triggers": [
            "failing to respond within 45 days to consumer request",
            "missing required privacy policy disclosures",
            "not providing required privacy notices",
        ],
    },
    "1798.135": {
        "title": "Methods of Limiting Sale and Use of Personal Information",
        "keywords": ["do not sell", "opt-out link", "homepage", "Do Not Sell My Personal Information"],
        "violation_triggers": [
            "no Do Not Sell link on homepage",
            "missing opt-out mechanism on website",
        ],
    },
    "1798.145": {
        "title": "Exemptions",
        "keywords": ["exempt", "exception", "federal law", "HIPAA", "FCRA", "law enforcement"],
        "violation_triggers": [],
    },
    "1798.150": {
        "title": "Personal Information Security Breaches",
        "keywords": ["breach", "security", "unauthorized access", "encryption", "nonencrypted"],
        "violation_triggers": [
            "data breach due to inadequate security procedures",
            "unauthorized access to nonencrypted personal information",
        ],
    },
    "1798.155": {
        "title": "Administrative Enforcement and Penalties",
        "keywords": ["fine", "penalty", "enforcement", "2500", "7500", "California Privacy Protection Agency"],
        "violation_triggers": [],
    },
}

# ── Embedded statute text (verbatim key excerpts) ─────────────────────────────
EMBEDDED_TEXTS: Dict[str, str] = {
    "1798.100": """1798.100. General Duties of Businesses that Collect Personal Information

(a) A business that controls the collection of a consumer's personal information shall, at or
before the point of collection, inform consumers of the following:
(1) The categories of personal information to be collected and the purposes for which the
categories of personal information are collected or used and whether that information is sold
or shared. A business shall not collect additional categories of personal information or use
personal information collected for additional purposes that are incompatible with the disclosed
purpose without providing the consumer with notice consistent with this section.
(2) If the business collects sensitive personal information, the categories of sensitive personal
information to be collected and the purposes for which they are collected or used.
(3) The length of time the business intends to retain each category of personal information.
(c) A business's collection, use, retention, and sharing of a consumer's personal information
shall be reasonably necessary and proportionate to achieve the purposes for which the personal
information was collected or processed, and not further processed in a manner that is
incompatible with those purposes.""",

    "1798.105": """1798.105. Consumers Right to Delete Personal Information

(a) A consumer shall have the right to request that a business delete any personal information
about the consumer which the business has collected from the consumer.
(c)(1) A business that receives a verifiable consumer request to delete the consumer's personal
information shall delete the consumer's personal information from its records, notify any service
providers or contractors to delete the consumer's personal information from their records, and
notify all third parties to whom the business has sold or shared the personal information to
delete the consumer's personal information unless this proves impossible or involves
disproportionate effort.
(d) A business shall not be required to comply with a consumer's request to delete the
consumer's personal information if it is reasonably necessary for the business to maintain the
consumer's personal information to complete a transaction, comply with a legal obligation,
exercise free speech, or engage in scientific research with informed consent.""",

    "1798.106": """1798.106. Consumers Right to Correct Inaccurate Personal Information

(a) A consumer shall have the right to request a business that maintains inaccurate personal
information about the consumer to correct that inaccurate personal information, taking into
account the nature of the personal information and the purposes of the processing.
(c) A business that receives a verifiable consumer request to correct inaccurate personal
information shall use commercially reasonable efforts to correct the inaccurate personal
information as directed by the consumer.""",

    "1798.110": """1798.110. Consumers Right to Know What Personal Information is Being Collected

(a) A consumer shall have the right to request that a business that collects personal information
disclose to the consumer:
(1) The categories of personal information it has collected about that consumer.
(2) The categories of sources from which the personal information is collected.
(3) The business or commercial purpose for collecting, selling, or sharing personal information.
(4) The categories of third parties to whom the business discloses personal information.
(5) The specific pieces of personal information it has collected about that consumer.
A business is not obligated to provide information to the same consumer more than twice in a
12-month period.""",

    "1798.115": """1798.115. Consumers Right to Know What Personal Information is Sold or Shared

(a) A consumer shall have the right to request that a business that sells or shares personal
information disclose:
(1) The categories of personal information collected about the consumer.
(2) The categories of personal information sold or shared and the categories of third parties
to whom the personal information was sold or shared.
(3) The categories of personal information disclosed for a business purpose.
(d) A third party shall not sell or share personal information about a consumer that has been
sold to the third party by a business unless the consumer has received explicit notice and is
provided an opportunity to exercise the right to opt-out.""",

    "1798.120": """1798.120. Consumers Right to Opt Out of Sale or Sharing of Personal Information

(a)(1) A consumer shall have the right, at any time, to direct a business that sells or shares
personal information about the consumer to third parties not to sell or share the consumer's
personal information. This right may be referred to as the right to opt out of sale or sharing.
(b) A business that sells consumers' personal information to, or shares it with, third parties
shall provide notice to consumers that this information may be sold or shared and that
consumers have the right to opt out.
(c) A business shall not sell or share the personal information of consumers if the business has
actual knowledge that the consumer is less than 16 years of age, unless the consumer, in the
case of consumers at least 13 years of age and less than 16 years of age, or the consumer's
parent or guardian, in the case of consumers who are less than 13 years of age, has
affirmatively authorized the sale or sharing of the consumer's personal information.
A business that willfully disregards the consumer's age shall be deemed to have had actual
knowledge of the consumer's age.""",

    "1798.121": """1798.121. Consumers Right to Limit Use of Sensitive Personal Information

(a) A consumer shall have the right, at any time, to direct a business that collects sensitive
personal information about the consumer to limit its use of the consumer's sensitive personal
information to that use which is necessary to perform the services or provide the goods
reasonably expected by an average consumer.
Sensitive personal information includes: social security numbers, financial account credentials,
precise geolocation, racial or ethnic origin, religious beliefs, union membership, contents of
communications, genetic data, biometric information for identification purposes, health
information, and sex life or sexual orientation information.""",

    "1798.125": """1798.125. Consumers Right of No Retaliation Following Opt Out

(a)(1) A business shall not discriminate against a consumer because the consumer exercised
any of the consumer's rights under this title, including, but not limited to, by:
(A) Denying goods or services to the consumer.
(B) Charging different prices or rates for goods or services, including through the use of
discounts or other benefits or imposing penalties.
(C) Providing a different level or quality of goods or services to the consumer.
(D) Suggesting that the consumer will receive a different price or rate for goods or services
or a different level or quality of goods or services.
(2) Nothing in this subdivision prohibits a business from charging a consumer a different price
or rate if that difference is reasonably related to the value provided to the business by the
consumer's data.""",

    "1798.130": """1798.130. Notice, Disclosure, Correction and Deletion Requirements

(a) A business shall:
(1) Make available two or more designated methods for submitting requests, including at
a minimum a toll-free telephone number.
(2) Disclose and deliver the required information to a consumer free of charge, correct
inaccurate personal information, or delete a consumer's personal information, within 45 days
of receiving a verifiable consumer request.
(5) Disclose the following information in its online privacy policy updated at least annually:
A description of consumers' rights, categories of personal information collected, sources,
business purposes, and categories of third parties to whom information is disclosed.""",

    "1798.135": """1798.135. Methods of Limiting Sale and Use of Personal Information

(a) A business that sells or shares consumers' personal information shall provide:
(1) A clear and conspicuous link on the business's internet homepages, titled "Do Not Sell
or Share My Personal Information," to an internet web page that enables a consumer to
opt out of the sale or sharing of the consumer's personal information.
(2) A clear and conspicuous link titled "Limit the Use of My Sensitive Personal Information."
(c) A business shall not require a consumer to create an account or provide additional
information beyond what is necessary to direct the business not to sell or share personal
information.""",

    "1798.145": """1798.145. Exemptions

The obligations imposed on businesses by this title shall not restrict a business's ability to:
(A) Comply with federal, state, or local laws or comply with a court order or subpoena.
(B) Comply with civil, criminal, or regulatory inquiries by government authorities.
This title shall not apply to: medical information governed by HIPAA or CMIA, personal
information collected under the Gramm-Leach-Bliley Act, or clinical trial data.""",

    "1798.150": """1798.150. Personal Information Security Breaches

(a)(1) Any consumer whose nonencrypted and nonredacted personal information is subject to
an unauthorized access and exfiltration, theft, or disclosure as a result of the business's
violation of the duty to implement and maintain reasonable security procedures and practices
appropriate to the nature of the information to protect the personal information may institute
a civil action to recover damages of not less than $100 and not more than $750 per consumer
per incident, or actual damages, whichever is greater.""",

    "1798.155": """1798.155. Administrative Enforcement and Penalties

(a) Any business, service provider, contractor, or other person that violates this title shall be
liable for an administrative fine of not more than $2,500 for each violation or $7,500 for each
intentional violation or violations involving personal information of consumers the business has
actual knowledge are under 16 years of age, in an administrative enforcement action brought
by the California Privacy Protection Agency.""",
}


def _extract_pdf_text(pdf_path: str) -> str:
    try:
        import fitz
        doc = fitz.open(pdf_path)
        return "".join(page.get_text() for page in doc)
    except Exception as e:
        print(f"[PDF] PyMuPDF error: {e}")
        return ""


def _parse_sections(text: str) -> List[Dict]:
    chunks = []
    pattern = re.compile(r'(?m)^(1798\.\d+(?:\.\d+)?)\.\s')
    starts = {}
    for m in pattern.finditer(text):
        sid = m.group(1)
        if sid not in starts:
            starts[sid] = m.start()

    sorted_ids = sorted(starts, key=lambda s: starts[s])
    for i, sid in enumerate(sorted_ids):
        if sid not in SECTION_META:
            continue
        start = starts[sid]
        end = starts.get(sorted_ids[i + 1], len(text)) if i + 1 < len(sorted_ids) else len(text)
        raw = text[start:end].strip()
        raw = re.sub(r'\n{3,}', '\n\n', re.sub(r' {2,}', ' ', raw))
        meta = SECTION_META[sid]
        chunks.append({
            "section_id": sid,
            "section_label": f"Section {sid}",
            "title": meta["title"],
            "full_text": raw[:2000],
            "keywords": meta["keywords"],
            "violation_triggers": meta["violation_triggers"],
        })
    return chunks


def load_chunks(pdf_path: str = None) -> List[Dict]:
    if pdf_path and os.path.isfile(pdf_path):
        text = _extract_pdf_text(pdf_path)
        if text.strip():
            chunks = _parse_sections(text)
            if len(chunks) >= 8:
                print(f"[PDF] Parsed {len(chunks)} sections from PDF ✓")
                return chunks

    print("[PDF] Using embedded section texts ✓")
    return [
        {
            "section_id": sid,
            "section_label": f"Section {sid}",
            "title": SECTION_META[sid]["title"],
            "full_text": EMBEDDED_TEXTS[sid],
            "keywords": SECTION_META[sid]["keywords"],
            "violation_triggers": SECTION_META[sid]["violation_triggers"],
        }
        for sid in EMBEDDED_TEXTS
    ]
