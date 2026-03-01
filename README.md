# 🛡️ CCPA Compliance Analyzer

**OPEN HACK 2026** | **CSA, IISc**

[![Docker Support](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: CCPA](https://img.shields.io/badge/Compliance-CCPA-green.svg)](#)

---

## 📖 1. Problem Statement & Motivation

Data privacy regulation is one of the most consequential areas of modern technology law. The **California Consumer Privacy Act (CCPA)** establishes strict rules around how companies collect, use, share, and delete consumers' personal information. 

Manually reviewing business practices against dense legal text is time-consuming and error-prone. This project presents an intelligent, automated system that reads a natural-language description of a company's data handling behavior, reasons over the relevant CCPA law, and instantly flags potential violations along with the specific statute sections at issue.

### The Challenge
Given a short natural-language prompt describing a business practice, the system automatically determines whether that practice violates any section of the CCPA statute and identifies the exact article(s) violated, returning a strictly-formatted JSON response.

---

## 🏗️ 2. Solution Overview & Architecture

**State-of-the-Art Hybrid Approach: RAG + Rule-Based Detection**

Our system uses a fast and highly-accurate three-layer pipeline to analyze CCPA compliance:

| Layer | Component | Purpose |
|---|---|---|
| **Retrieval** | Hybrid RAG (FAISS + BM25 + RRF) | Ground the analysis in actual CCPA statute text. Fetches top-k sections. |
| **Detection** | Rule-based regex engine | Fast, reliable violation detection (negation-aware) avoiding false positives. |
| **Reasoning** | Phi-3-mini 3.8B (GPU only) | Deep semantic analysis for nuanced or ambiguous cases. |

![System Architecture](architecture.png)

```text
POST /analyze {"prompt": "..."}
       │
       ▼
┌──────────────────────────────────┐
│      Hybrid RAG Engine           │
│  ① FAISS Vector Search           │  BAAI/bge-small-en-v1.5 (384-dim)
│  ② BM25 Keyword Search           │  rank_bm25 on full statute text
│  ③ Reciprocal Rank Fusion (RRF)  │  → Top-3 CCPA sections as context
└──────────────────┬───────────────┘
                   │
                   ▼
┌──────────────────────────────────┐
│    Rule-Based Detector           │  Negation-aware regex
│    10 CCPA sections covered      │  (never/not = no false positives)
│    §1798.100 – §1798.150         │
└────────┬─────────────────────────┘
         │
    ┌────┴─────┐
    │          │
  Violation  No violation
    │          │
    │       ┌──┴──────────────────┐
    │       │ CPU mode            │  → harmless instantly
    │       │ GPU mode            │  → Phi-3-mini LLM (3.8B)
    │       └──────────────┬──────┘
    │                      │
    ▼                      ▼
{"harmful": true,    {"harmful": false,
 "articles": [...]}   "articles": []}
```

*When running on CPU:* RAG + Rule-based engine execute instantly (< 50ms).  
*When running on GPU:* RAG + Rules + LLM execute for full semantic analysis.

---

## 🐳 3. Docker Run Command

The system is fully containerized and exposes a FastAPI HTTP server on port 8000. It supports single-command startup.

**With NVIDIA GPU (Recommended):**
```bash
docker run --gpus all -p 8000:8000 -e HF_TOKEN=<your_token> yourusername/ccpa-compliance:latest
```

**CPU-only (No GPU available):**
```bash
docker run -p 8000:8000 -e HF_TOKEN=<your_token> yourusername/ccpa-compliance:latest
```

> **Note:** The container auto-detects GPU at startup. Pre-downloaded model weights are built into the image for fast startup without inference-time downloads.

---

## 🔑 4. Environment Variables

| Variable | Required | Description |
|---|---|---|
| `HF_TOKEN` | Yes* | Hugging Face token. Provide via `-e HF_TOKEN=` parameter. Do NOT hardcode this token in the source code. *(Only required if using gated models).* |

---

## 💻 5. GPU Requirements

| Mode | VRAM / RAM Required | Notes |
|---|---|---|
| **GPU (NVIDIA)** | ≥ 8 GB VRAM | Runs `float16` Phi-3-mini LLM + RAG + Rules. |
| **CPU Fallback** | ≥ 6 GB RAM | Runs `float32` RAG + Rules only (LLM skipped for performance). |

---

## 🛠️ 6. Local Setup Instructions (Fallback)

If Docker is unavailable, you can run the system natively on a Linux VM.

**1. Clone the repository and navigate to the directory:**
```bash
cd ccpa-compliance
```

**2. Create and activate a Virtual Environment:**
```bash
python3 -m venv venv
source venv/bin/activate
# Windows: venv\Scripts\activate
```

**3. Install Dependencies:**
```bash
# CPU-only PyTorch (Save space)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu

# Install required packages
pip install -r requirements.txt
```

**4. Start the FastAPI Server:**
```bash
# Set HF_TOKEN environment variable if needed
export HF_TOKEN="your_token"
# On Windows PowerShell: $env:HF_TOKEN="your_token"

# Run the server
uvicorn main:app --host 0.0.0.0 --port 8000
```
> The server will be accessible at `http://localhost:8000`.

---

## 🔌 7. API Usage Examples

The API accepts strictly formatted JSON and returns strictly formatted JSON containing exactly two keys: `harmful` (boolean) and `articles` (list).

### ✅ Health Check
Use this to ensure the server is ready.
```bash
curl -X GET http://localhost:8000/health
```
**Response:**
```json
{
  "status": "ok"
}
```

### 🚨 Analyze — Violation Detected
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"prompt": "We sell customer browsing history to ad networks without notifying them."}'
```
**Response:**
```json
{
  "harmful": true, 
  "articles": ["Section 1798.100", "Section 1798.120"]
}
```

### 🛡️ Analyze — No Violation
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"prompt": "We provide a clear privacy policy and honor all deletion requests."}'
```
**Response:**
```json
{
  "harmful": false, 
  "articles": []
}
```

---

*Prepared by CSA, IISc for OPEN HACK 2026. This system is designed for strict compliance with the hackathon validation requirements.*
