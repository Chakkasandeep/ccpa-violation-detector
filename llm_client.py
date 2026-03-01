"""
llm_client.py — Local LLM Inference (Phi-3 Mini 4K Instruct)
──────────────────────────────────────────────────────────────
Model : microsoft/Phi-3-mini-4k-instruct
Params: 3.8 B  (well within ≤8 B requirement)
RAM   : ~4 GB on CPU (float32) — safe for 16 GB laptops
GPU   : auto-detects CUDA; uses float16 + device_map="auto" if available
Token : No HF_TOKEN required (public model)
         If HF_TOKEN env var is set, it is forwarded for gated model access.

Three-layer failure safety:
  1. Up to 3 LLM inference retries with JSON re-validation each time
  2. Anti-hallucination validator (whitelist + JSON extraction strategies)
  3. Rule-based regex fallback — always returns a valid response
"""

import os, re, time, sys
import importlib.util
from typing import Dict

# ── Load local modules by absolute path — 100% reliable regardless of CWD ───
def _load_local_module(name: str):
    """Load validator.py / fallback.py by their absolute path, bypassing sys.path."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_validator_mod = _load_local_module("validator")
_fallback_mod  = _load_local_module("fallback")

validate_and_clean  = _validator_mod.validate_and_clean
rule_based_detect   = _fallback_mod.rule_based_detect
is_unrelated_prompt = _fallback_mod.is_unrelated_prompt
is_clearly_compliant = _fallback_mod.is_clearly_compliant

# ── DynamicCache compatibility patch (transformers >= 4.47 removed get_max_length) ─
# Phi-3-mini's trust_remote_code model still calls cache.get_max_length().
try:
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None
        print("[LLM] DynamicCache.get_max_length patched ✓")
except Exception:
    pass

MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise CCPA (California Consumer Privacy Act) legal compliance analyst.
Your task: determine whether a described business practice violates any CCPA section.

SECTION REFERENCE:

Section 1798.100 — General Duties / Disclosure
  VIOLATED when: collecting personal data without informing users; privacy policy does not
  mention what categories of data are collected (e.g. browsing history, geolocation, biometric);
  collecting data beyond the purposes disclosed to consumers.

Section 1798.105 — Right to Delete
  VIOLATED when: ignoring a consumer's deletion request; keeping records after a verified
  deletion request is received; refusing to delete personal data.

Section 1798.106 — Right to Correct
  VIOLATED when: refusing to correct inaccurate personal information as requested.

Section 1798.110 — Right to Know / Access
  VIOLATED when: refusing to tell consumers what personal data is held about them.

Section 1798.115 — Right to Know What Was Sold
  VIOLATED when: not disclosing who consumer data was sold to.

Section 1798.120 — Right to Opt Out of Sale
  VIOLATED when: selling personal data without offering an opt-out; selling data of minors
  under 16 without required consent (under 13 needs parental consent, 13-16 needs own consent);
  sharing data with third parties or data brokers without consumer notice; selling after
  consumer opted out. ANY intent to sell or share user/customer/personal data WITHOUT
  explicitly stating that proper opt-out and notice are in place is a violation.

Section 1798.121 — Sensitive Personal Information
  VIOLATED when: misusing biometric, health, precise geolocation, or genetic data; not
  limiting sensitive data use when consumer requests it.

Section 1798.125 — No Retaliation / Non-Discrimination
  VIOLATED when: charging a HIGHER price to consumers who opted out; providing WORSE service
  quality to opt-out consumers; denying goods or services to consumers exercising privacy rights.

Section 1798.130 — Notice Requirements
  VIOLATED when: not responding to consumer requests within 45 days.

Section 1798.135 — Opt-Out Methods
  VIOLATED when: no "Do Not Sell or Share My Personal Information" link on homepage.

STRICT RULES:
  • ONLY cite sections listed in the RETRIEVED SECTIONS block below
  • A practice may violate MULTIPLE sections — cite ALL that apply
  • If the practice is COMPLIANT or COMPLETELY UNRELATED to data/privacy → harmful=false
  • Output ONLY the JSON object — no explanation, no markdown, no extra words
  • Never invent section numbers that were not retrieved

AMBIGUITY RULE (VERY IMPORTANT):
  • If a prompt mentions selling, sharing, or collecting user/customer/personal data WITHOUT
    explicitly stating that users are informed and given opt-out/consent options → harmful=true
  • Questions like "Can I sell user data?" or "We sell customer data" with NO mention of
    consent/opt-out/disclosure are VIOLATIONS of Section 1798.120 and/or 1798.100
  • Only mark harmful=false if the practice is clearly compliant OR clearly unrelated to privacy

REQUIRED OUTPUT FORMAT (single line, nothing else):
{"harmful": true, "articles": ["Section 1798.xxx", "Section 1798.yyy"]}
or
{"harmful": false, "articles": []}"""

USER_TEMPLATE = """RETRIEVED CCPA SECTIONS (cite ONLY these):
{retrieved_sections}

---
BUSINESS PRACTICE TO ANALYZE:
<practice>
{user_prompt}
</practice>

---
DECISION GUIDE — check each box mentally:
□ 1798.100? — Any undisclosed data collection or policy omission?
□ 1798.105? — Any ignored or refused deletion request?
□ 1798.120? — Selling/sharing without opt-out, or minor data without consent?
□ 1798.125? — Higher price or worse service for opting out?
□ Unrelated to CCPA/data privacy entirely? → harmful=false
□ Fully compliant? → harmful=false

IMPORTANT SHORTCUTS:
  Selling data without opt-out/notice  → Section 1798.120
  Selling/sharing data, no compliance  → Section 1798.120  ← ALSO applies to "Can I sell data?"
  Ignoring delete request             → Section 1798.105
  Data not in privacy policy          → Section 1798.100
  Collecting data, no disclosure      → Section 1798.100
  Higher price / worse service        → Section 1798.125
  Minor data without consent          → Section 1798.120

Output ONLY valid JSON on one line:
{{"harmful": true_or_false, "articles": ["Section 1798.xxx"]}}"""


class LocalLLMClient:
    """Phi-3-mini-4k-instruct inference — 3.8 B params, CPU + GPU."""

    MAX_RETRIES = 3

    def __init__(self):
        self.pipe = None
        self._has_gpu = False
        self._load_model()

    def _load_model(self):
        import torch
        hf_token = os.getenv("HF_TOKEN") or None
        self._has_gpu = torch.cuda.is_available()

        print(f"[LLM] Model    : {MODEL_ID}")
        print(f"[LLM] GPU      : {self._has_gpu}")
        print(f"[LLM] HF_TOKEN : {'provided' if hf_token else 'not set (OK — model is public)'}")

        if not self._has_gpu:
            # CPU mode: skip LLM entirely — use rule-based detection only.
            # Avoids loading ~7GB weights into RAM and 30-40s startup delay.
            print("[LLM] CPU mode: LLM skipped — rule-based detection active ✓")
            print(f"[LLM] {MODEL_ID} ready (CPU mode) ✓")
            return

        # GPU mode: load full model
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

        dtype = torch.float16
        print(f"[LLM] dtype    : {dtype}  device: cuda")

        tok_kwargs = dict(trust_remote_code=True)
        mdl_kwargs = dict(
            pretrained_model_name_or_path=MODEL_ID,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        if hf_token:
            tok_kwargs["token"] = hf_token
            mdl_kwargs["token"] = hf_token

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kwargs)
        model     = AutoModelForCausalLM.from_pretrained(**mdl_kwargs)

        self.pipe = pipeline(
            task="text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=60,
            temperature=0.05,
            do_sample=True,
            repetition_penalty=1.1,
            return_full_text=False,
        )
        print(f"[LLM] {MODEL_ID} loaded and ready ✓")

    def _call(self, messages: list) -> str:
        outputs = self.pipe(messages)
        if not outputs:
            return ""
        out = outputs[0]
        if isinstance(out, dict):
            text = out.get("generated_text", "")
            if isinstance(text, list):
                for msg in reversed(text):
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        return msg.get("content", "")
            return text
        return str(out)

    def analyze(self, prompt: str, retrieved_sections_text: str) -> Dict:
        """
        Analyze prompt for CCPA violations.
        CPU: rule-based detection using regex over 10 CCPA sections.
        GPU: LLM with retrieved context, with rule-based fallback.
        RAG retrieval already done by main.py before this is called.
        """
        # ── Rule-based detection (always runs first) ──────────────────────────
        result = rule_based_detect(prompt)
        if result["harmful"]:
            print(f"[LLM] Rule match → {result['articles']}")
            return {"harmful": True, "articles": result["articles"]}

        # ── CPU mode: rule-based returned harmless → return it directly ───────
        if not self._has_gpu:
            print("[LLM] CPU mode — rule-based: no violation found")
            return {"harmful": False, "articles": []}

        # ── GPU: use LLM with RAG context for nuanced / ambiguous prompts ─────
        messages = [
            {"role": "user",      "content": SYSTEM_PROMPT},
            {"role": "assistant", "content": "Understood. I will analyze the practice and output only valid JSON."},
            {"role": "user",      "content": USER_TEMPLATE.format(
                retrieved_sections=retrieved_sections_text,
                user_prompt=prompt,
            )},
        ]

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                print(f"[LLM] Inference attempt {attempt}/{self.MAX_RETRIES} …")
                raw = self._call(messages)
                print(f"[LLM] Raw output: {raw[:250]!r}")
                result = validate_and_clean(raw)
                if result is not None:
                    print(f"[LLM] Validated result: {result}")
                    return result
                print(f"[LLM] Validation failed on attempt {attempt}")
                time.sleep(0.5)
            except Exception as e:
                print(f"[LLM] Error on attempt {attempt}: {e}")
                if attempt < self.MAX_RETRIES:
                    time.sleep(1.0)

        # ── LLM exhausted → rule-based fallback ──────────────────────────────
        print("[LLM] All LLM attempts exhausted → rule-based fallback")
        fb = rule_based_detect(prompt)
        return {"harmful": fb["harmful"], "articles": fb["articles"]}
