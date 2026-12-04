"""
Version 2 of the extractor (before Qwen2-VL): a fine-tuned Donut model and
RapidOCR run side by side, then cross-checked.

Donut was fine-tuned on Google Colab on ~2,000 labeled receipt images to emit
`<s_receipt>{"transaction_id": "..."}`. Generative models can "hallucinate" a
near-copy of a real number, so the two readers are reconciled:

* every OCR candidate that matches a known format is kept;
* a Donut answer is kept only if it is NOT a near-duplicate (similarity >= 0.88)
  of an OCR candidate of the same length. A near-duplicate means both engines
  read the same number and Donut changed a digit; the OCR reading wins.

Kept for reference: production now uses Qwen2-VL-7B (service/app.py), which
handled varied receipt layouts better than this pair.
"""

from __future__ import annotations

import io
import re
from difflib import SequenceMatcher

import cv2
import numpy as np
import torch
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from transformers import DonutProcessor, VisionEncoderDecoderModel

VALID_LENGTHS = {9, 12, 15}
SIMILARITY_THRESHOLD = 0.88
BANNED_PREFIXES = ("09", "963", "961", "964", "966", "971", "011", "2024", "2025", "2026", "2027", "000")
TASK_PROMPT = '<s_receipt>{"transaction_id": "'


class DonutOcrExtractor:
    def __init__(self, model_dir: str) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = DonutProcessor.from_pretrained(model_dir)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(self.device).eval()
        self.ocr = RapidOCR()

    def _donut(self, image_bytes: bytes) -> set[str]:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.to(self.device)
        tok = self.processor.tokenizer
        decoder_input_ids = tok(TASK_PROMPT, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=128,
                num_beams=4,
                early_stopping=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                bad_words_ids=[[tok.unk_token_id]],
            )
        seq = self.processor.batch_decode(out)[0]
        seq = seq.replace(tok.eos_token, "").replace(tok.pad_token, "")
        digits = re.sub(r"\D", "", seq.split(":")[-1])
        return {digits} if len(digits) in VALID_LENGTHS else set()

    def _ocr(self, image_bytes: bytes) -> set[str]:
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        lines, _ = self.ocr(img)
        found: set[str] = set()
        for line in lines or []:
            text = re.sub(r"\s+", "", line[1].translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")))
            long_ids = re.findall(r"(800\d{12})(?!\d)", text) or re.findall(r"(600\d{9})(?!\d)", text)
            found.update(long_ids)
            found.update(n for n in re.findall(r"(?<!\d)(\d{9})(?!\d)", text) if not n.startswith(BANNED_PREFIXES))
        return found

    def extract(self, image_bytes: bytes) -> list[str]:
        ocr_ids = self._ocr(image_bytes)
        return sorted(reconcile(self._donut(image_bytes), ocr_ids))


def reconcile(donut_ids: set[str], ocr_ids: set[str]) -> set[str]:
    """Merge both readers; drop Donut answers that are near-copies of an OCR reading."""
    result = set(ocr_ids)
    for d in donut_ids:
        near_copy = any(
            len(d) == len(o) and SequenceMatcher(None, d, o).ratio() >= SIMILARITY_THRESHOLD
            for o in ocr_ids
        )
        if not near_copy:
            result.add(d)
    return {n for n in result if len(n) in VALID_LENGTHS}
