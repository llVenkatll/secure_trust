from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List


MALICIOUS_PATTERNS = [
    r"(--|\bUNION\b|\bSELECT\b|\bDROP\b|\bINSERT\b|\bDELETE\b)",
    r"(\.\./|/etc/passwd|cmd\.exe|powershell)",
    r"(<script|</script>|javascript:)",
    r"([;$`])",
]


def reject_malicious_text(value: str) -> None:
    for pattern in MALICIOUS_PATTERNS:
        if re.search(pattern, value, re.IGNORECASE):
            raise ValueError(f"Rejected potentially malicious input matching pattern: {pattern}")


def validate_temperature_sequence(sequence: Iterable[float]) -> List[float]:
    values = list(sequence)
    if len(values) != 48:
        raise ValueError("Expected exactly 48 hourly readings.")
    for value in values:
        if not (35.0 <= float(value) <= 41.0):
            raise ValueError("Temperature reading outside physiological range 35C-41C.")
    return [float(v) for v in values]


def fingerprint_payload(payload: Dict) -> str:
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class SecurityCheckResult:
    accepted: bool
    reasons: List[str]


def run_security_checks(payload: Dict) -> SecurityCheckResult:
    reasons = []
    for key, value in payload.items():
        if isinstance(value, str):
            try:
                reject_malicious_text(value)
            except ValueError as exc:
                reasons.append(f"{key}: {exc}")
    accepted = len(reasons) == 0
    return SecurityCheckResult(accepted=accepted, reasons=reasons)
