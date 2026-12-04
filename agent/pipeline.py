"""
The agent's receipt flow, independent of the chat platform.

    image bytes -> extraction service -> transaction ID -> ledger -> verdict

In production this is driven by a Telegram client: each photo a customer sends
is passed to `handle_receipt`, and a DUPLICATE verdict is posted to the
operations group with the original receipt attached. Any messaging platform
can call it the same way.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass
from typing import Optional

import httpx

from .dedup import Match, ReceiptLedger

log = logging.getLogger("receipt_agent")


class Verdict(enum.Enum):
    NOT_A_RECEIPT = "not_a_receipt"      # no valid transaction ID found
    NEW = "new"                          # first time this ID is seen; recorded
    DUPLICATE = "duplicate"              # ID already used; hold and alert
    SERVICE_DOWN = "service_down"        # extraction service unreachable


@dataclass(frozen=True)
class Result:
    verdict: Verdict
    trans_id: Optional[str] = None
    original: Optional[Match] = None


class ReceiptAgent:
    def __init__(self, ledger: ReceiptLedger, service_url: str = "http://127.0.0.1:8000",
                 timeout_s: float = 30.0) -> None:
        self.ledger = ledger
        self.service_url = service_url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=timeout_s)

    async def healthy(self) -> bool:
        try:
            r = await self._http.get(f"{self.service_url}/health")
            return r.status_code == 200 and r.json().get("status") == "alive"
        except httpx.HTTPError:
            return False

    async def handle_receipt(self, image: bytes, user_id: int,
                             message_id: Optional[int] = None) -> Result:
        try:
            r = await self._http.post(
                f"{self.service_url}/extract_receipt",
                files={"file": ("receipt.jpg", image, "image/jpeg")},
            )
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPError:
            log.exception("extraction service unavailable")
            return Result(Verdict.SERVICE_DOWN)

        trans_id = data.get("extracted_id") if data.get("success") else None
        if not trans_id:
            return Result(Verdict.NOT_A_RECEIPT)

        original = self.ledger.check_and_record(trans_id, user_id, message_id)
        if original:
            log.warning("duplicate receipt %s (first sent by user %s)", trans_id, original.user_id)
            return Result(Verdict.DUPLICATE, trans_id, original)
        return Result(Verdict.NEW, trans_id)

    async def aclose(self) -> None:
        await self._http.aclose()
