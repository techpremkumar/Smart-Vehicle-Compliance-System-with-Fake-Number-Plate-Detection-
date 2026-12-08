"""Dependency-free helpers for number-plate normalization and review decisions."""

from __future__ import annotations

import re


def normalize_plate(value: str | None) -> str:
    """Remove separators and non-alphanumeric characters from OCR text."""
    if not value:
        return ""
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def determine_status(
    plate_number: str,
    confidence: float,
    registry: set[str] | None,
    threshold: float,
) -> str:
    """Return a conservative registry-review status.

    A local registry match is not proof of legal authenticity, and a mismatch
    is not proof of fraud.
    """
    if not plate_number or confidence < threshold or registry is None:
        return "UNVERIFIED"
    if plate_number in registry:
        return "REGISTRY_MATCH"
    return "REVIEW_REQUIRED"
