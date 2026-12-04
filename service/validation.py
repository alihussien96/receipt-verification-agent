"""
Validation layer ("regex shield") for transaction IDs read by the vision model.

A vision-language model can return the wrong number: a phone number, an amount,
a date, or a plausible-looking ID it invented. This layer only accepts output
that matches the known ID formats of the supported payment providers, and falls
back to scanning every number in the raw output when the JSON field is wrong.

Formats are configuration, not code: each provider is a rule of allowed
lengths, optional required prefixes, and forbidden prefixes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional


@dataclass(frozen=True)
class IdRule:
    """One provider's transaction-ID format."""

    name: str
    lengths: frozenset[int]
    required_prefixes: tuple[str, ...] = ()
    forbidden_prefixes: tuple[str, ...] = ()

    def matches(self, digits: str) -> bool:
        if len(digits) not in self.lengths:
            return False
        if self.required_prefixes and not digits.startswith(self.required_prefixes):
            return False
        if self.forbidden_prefixes and digits.startswith(self.forbidden_prefixes):
            return False
        return True


# Example rule set, shaped like the providers in the production deployment.
# Phone-number country/carrier prefixes are forbidden so a phone number on the
# receipt is never mistaken for a transaction ID.
PHONE_PREFIXES = ("09", "961", "963", "964")

DEFAULT_RULES: tuple[IdRule, ...] = (
    IdRule("mobile_wallet_a", frozenset({12, 13, 14, 15}), required_prefixes=("600", "800")),
    IdRule("wallet_b", frozenset({9}), forbidden_prefixes=PHONE_PREFIXES),
    IdRule("remittance_c", frozenset({10}), forbidden_prefixes=PHONE_PREFIXES),
)

_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)
_DIGITS = re.compile(r"\d+")
# Arabic-Indic digits appear on many receipts; normalise them before matching.
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalise(text: str) -> str:
    return text.translate(_ARABIC_DIGITS)


def is_valid_id(digits: str, rules: Iterable[IdRule] = DEFAULT_RULES) -> bool:
    return any(rule.matches(digits) for rule in rules)


def extract_transaction_id(
    model_output: str, rules: Iterable[IdRule] = DEFAULT_RULES
) -> Optional[str]:
    """Return a validated transaction ID from raw model output, or None.

    1. Prefer the `extracted_id` field of the first JSON object in the output.
    2. Otherwise take the longest number anywhere in the output that matches a rule.
    """
    rules = tuple(rules)
    text = normalise(model_output)

    match = _JSON_OBJECT.search(text)
    if match:
        try:
            candidate = re.sub(r"\D", "", str(json.loads(match.group(0)).get("extracted_id", "")))
        except (json.JSONDecodeError, AttributeError):
            candidate = ""
        if candidate and is_valid_id(candidate, rules):
            return candidate

    for number in sorted(_DIGITS.findall(text), key=len, reverse=True):
        if is_valid_id(number, rules):
            return number
    return None
