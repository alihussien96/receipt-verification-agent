# Receipt Verification Agent

An AI agent that reads payment receipts sent as photos, extracts the transaction ID with a self-hosted vision-language model, and stops re-used receipts before they are credited.

In production since June 2026 for a high-volume payments operation:

| | |
|---|---|
| Receipts processed | **65,453** |
| Customers served | **2,141** |
| Duplicate receipts flagged | **1,806** (about 2.8% of submissions) |
| Model | Qwen2-VL-7B-Instruct, 4-bit, on one 16 GB GPU |

*Figures are from the production database and alert log, June – December 2026. Client details are withheld under NDA; the code here is a cleaned, anonymized version of the production system.*

## How it works

```mermaid
flowchart LR
    C[Customer sends<br/>receipt photo] --> A[Agent<br/>Telegram client]
    A -->|image| S[Extraction service<br/>FastAPI + Qwen2-VL-7B 4-bit]
    S --> V[Validation layer<br/>known ID formats]
    V -->|transaction ID| A
    A --> L[(Receipt ledger<br/>SQLite)]
    L -->|new| OK[Recorded]
    L -->|already used| D[Alert ops team<br/>with original receipt]
    H[Health monitor] -.->|/health| S
    H -.->|service down| D
```

1. **Extraction service** (`service/app.py`): FastAPI on localhost. Qwen2-VL-7B is loaded once in 4-bit (bitsandbytes) and shared by all requests; generation runs in a worker thread behind a GPU lock.
2. **Prompt** (`service/prompt.py`): the model must quote the text next to the number before giving the number, so its answer is tied to what is actually printed on the receipt.
3. **Validation layer** (`service/validation.py`): the model's answer is accepted only if it matches a known provider format (length, required prefix, no phone-number prefix). If the JSON field is wrong, every number in the output is tried, longest first.
4. **Ledger** (`agent/dedup.py`): each accepted ID is stored with who sent it. An ID already in the ledger is a re-used receipt; the agent alerts the operations team with the original submission. Optional fuzzy matching catches a one-digit misread of a receipt already used.
5. **Agent flow** (`agent/pipeline.py`): platform-independent `handle_receipt()` returning `NEW`, `DUPLICATE`, `NOT_A_RECEIPT` or `SERVICE_DOWN`.

## How the model choice evolved

| Version | Extractor | Why it changed |
|---|---|---|
| 1 | EasyOCR + regex | Could not read blurry or poorly photographed receipts reliably |
| 2 | **Donut fine-tuned on ~2,000 labeled receipts** (Google Colab) + RapidOCR, cross-checked | Better, but still weak on blurry photos, and a generative model can return a near-copy of a real number (answers within 0.88 similarity of an OCR reading were dropped in favour of the OCR value, see `legacy/donut_ocr_pipeline.py`) |
| 3 | **Qwen2-VL-7B, 4-bit**, prompted + validation layer | Current production. Reads blurry and varied receipts without per-layout training; runs on a single 16 GB GPU. |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m service.app            # serves on 127.0.0.1:8000; first start downloads the model

curl -F "file=@receipt.jpg;type=image/jpeg" http://127.0.0.1:8000/extract_receipt
# {"success": true, "extracted_id": "482193746", "latency_s": 1.9}
```

A hardened systemd unit is in `deploy/receipt-service.service`.

Tests (no GPU needed):

```bash
pip install -r requirements-dev.txt && pytest
```

## Security notes

- The service binds to localhost only; callers are local bots.
- Uploads are size-limited and type-checked, and the client's filename is never used in a file path.
- Secrets (bot credentials, chat IDs) live in a mode-600 `.env`, never in code; session files and databases are git-ignored.

## License

MIT
