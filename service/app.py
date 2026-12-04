"""
Receipt extraction service: FastAPI in front of a 4-bit quantized Qwen2-VL-7B.

    POST /extract_receipt   multipart image -> {"success": bool, "extracted_id": str | null, "latency_s": float}
    GET  /health            {"status": "alive"}

The model is loaded once at start-up and shared by all requests. Generation is
run in a worker thread behind a lock, so the event loop stays responsive and
only one request uses the GPU at a time. Bind to localhost: callers are local
bots, not the internet.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from .prompt import EXTRACTION_PROMPT
from .validation import extract_transaction_id

log = logging.getLogger("receipt_service")

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2-VL-7B-Instruct")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "150"))
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(title="Receipt extraction service")

_model = None
_processor = None
_gpu_lock = asyncio.Lock()


@app.on_event("startup")
def load_model() -> None:
    global _model, _processor
    log.info("Loading %s in 4-bit", MODEL_ID)
    _model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        ),
    )
    _processor = AutoProcessor.from_pretrained(MODEL_ID)
    log.info("Model ready")


@app.get("/health")
async def health() -> dict:
    return {"status": "alive" if _model is not None else "loading"}


def _generate(image_path: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": EXTRACTION_PROMPT},
            ],
        }
    ]
    text = _processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = _processor(
        text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to(_model.device)
    with torch.inference_mode():
        generated = _model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
    return _processor.batch_decode(trimmed, skip_special_tokens=True)[0]


@app.post("/extract_receipt")
async def extract_receipt(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "unsupported image type")

    started = time.perf_counter()
    workdir = tempfile.mkdtemp(prefix="receipt-")
    # Never trust the client's filename: a name like "../../x" would escape workdir.
    suffix = Path(file.filename or "").suffix.lower()
    image_path = os.path.join(workdir, "upload" + (suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"))

    try:
        size = 0
        with open(image_path, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "image too large")
                out.write(chunk)

        async with _gpu_lock:
            raw = await asyncio.to_thread(_generate, image_path)

        transaction_id = extract_transaction_id(raw)
        latency = round(time.perf_counter() - started, 2)
        log.info("extracted=%s latency=%ss", bool(transaction_id), latency)
        return {"success": transaction_id is not None, "extracted_id": transaction_id, "latency_s": latency}
    except HTTPException:
        raise
    except Exception:
        log.exception("extraction failed")
        return {"success": False, "extracted_id": None}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
