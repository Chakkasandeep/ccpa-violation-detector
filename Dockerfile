# ════════════════════════════════════════════════════════════════════════════
#  CCPA Compliance System — Dockerfile (Optimized)
#  OpenHack 2026 · CSA, IISc
#
#  Size optimizations:
#    • python:3.11-slim base (minimal OS footprint)
#    • Combine RUN layers → fewer image layers
#    • PIP_NO_CACHE_DIR=1 → no pip wheel cache stored
#    • Remove apt lists + __pycache__ in same RUN layer
#    • CPU-only PyTorch (saves ~1.3 GB vs CUDA build)
#    • Code auto-detects GPU at runtime (no CUDA libs in image)
# ════════════════════════════════════════════════════════════════════════════

FROM python:3.11-slim

# ── Environment ───────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/hf \
    TRANSFORMERS_CACHE=/app/.cache/hf \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/st \
    HF_TOKEN=""

WORKDIR /app

# ── System deps + cleanup in one layer ───────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python deps: CPU PyTorch first (saves ~1.3 GB), then requirements ─────────
COPY requirements.txt .
RUN pip install --upgrade pip --quiet \
    && pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu --quiet \
    && pip install -r requirements.txt --quiet \
    && find /usr/local/lib -name "*.pyc" -delete \
    && find /usr/local/lib -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# ── Application code ──────────────────────────────────────────────────────────
COPY main.py rag_engine.py llm_client.py pdf_parser.py validator.py fallback.py ./
COPY ccpa_statute.pdf .
COPY static/ ./static/

# ── Pre-cache embedding model: BAAI/bge-small-en-v1.5 (~130 MB) ──────────────
RUN python3 -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
print('[Docker] BAAI/bge-small-en-v1.5 cached OK')" \
    && find /app/.cache -name "*.pyc" -delete 2>/dev/null || true

# ── Pre-cache Phi-3-mini tokenizer (~5 MB) ────────────────────────────────────
RUN python3 -c "\
from transformers import AutoTokenizer; \
AutoTokenizer.from_pretrained('microsoft/Phi-3-mini-4k-instruct', trust_remote_code=True); \
print('[Docker] Phi-3-mini tokenizer cached OK')"

# ── Pre-cache Phi-3-mini weights (~7 GB) ─────────────────────────────────────
# Baked in → zero internet at startup. Public model — no HF_TOKEN needed.
RUN python3 -c "\
import torch; \
from transformers import AutoModelForCausalLM; \
AutoModelForCausalLM.from_pretrained( \
    'microsoft/Phi-3-mini-4k-instruct', \
    torch_dtype=torch.float32, \
    trust_remote_code=True, \
    low_cpu_mem_usage=True); \
print('[Docker] Phi-3-mini weights cached OK')" \
    && find /app/.cache -name "*.pyc" -delete 2>/dev/null || true

# ── Port + health check ───────────────────────────────────────────────────────
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=10s --start-period=180s --retries=20 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Single-command startup ────────────────────────────────────────────────────
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]