"""Batch number-plate OCR with optional trusted-registry comparison.

An OCR miss or registry mismatch is not proof of a fake number plate.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from pathlib import Path
from typing import Iterable

import cv2
import easyocr


LOGGER = logging.getLogger("plate_ocr")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def normalize_plate(value: str) -> str:
    """Keep only alphanumeric characters and normalize to uppercase."""
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def load_registry(path: Path | None) -> set[str] | None:
    """Load plate_number values from an optional CSV registry."""
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Registry CSV does not exist: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "plate_number" not in reader.fieldnames:
            raise ValueError("Registry CSV must contain a 'plate_number' column.")
        registry = {
            normalize_plate(row.get("plate_number", ""))
            for row in reader
            if normalize_plate(row.get("plate_number", ""))
        }

    LOGGER.info("Loaded %d normalized registration number(s).", len(registry))
    return registry


def extract_plate_text(reader: easyocr.Reader, image) -> tuple[str, float]:
    """Run OCR and return joined text plus mean confidence."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    ocr_results = reader.readtext(gray)
    fragments = []
    confidences = []
    for result in ocr_results:
        if len(result) < 3:
            continue
        text, confidence = str(result[1]).strip(), float(result[2])
        if text:
            fragments.append(text)
            confidences.append(confidence)

    raw_text = " ".join(fragments)
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return raw_text, mean_confidence


def determine_status(plate_number: str, confidence: float, registry: set[str] | None, threshold: float) -> str:
    if not plate_number or confidence < threshold:
        return "UNVERIFIED"
    if registry is None:
        return "UNVERIFIED"
    if plate_number in registry:
        return "VERIFIED"
    return "REVIEW_REQUIRED"


def process_images(
    input_dir: Path,
    reader: easyocr.Reader,
    registry: set[str] | None,
    confidence_threshold: float,
) -> list[dict[str, str | float]]:
    records: list[dict[str, str | float]] = []
    for image_path in sorted(input_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.warning("Could not read image: %s", image_path)
            records.append(
                {
                    "Image": image_path.name,
                    "Recognized Text": "",
                    "Normalized Plate": "",
                    "Confidence": 0.0,
                    "Status": "ERROR",
                    "Details": "Image could not be decoded",
                }
            )
            continue

        try:
            raw_text, confidence = extract_plate_text(reader, image)
            normalized = normalize_plate(raw_text)
            status = determine_status(normalized, confidence, registry, confidence_threshold)
            details = (
                "OCR produced no usable text or confidence was below threshold"
                if status == "UNVERIFIED" and not normalized
                else "No registry supplied; manual verification required"
                if status == "UNVERIFIED" and registry is None
                else "Exact registry match"
                if status == "VERIFIED"
                else "No exact registry match; manual review required"
                if status == "REVIEW_REQUIRED"
                else "OCR confidence below configured threshold; manual verification required"
            )
            records.append(
                {
                    "Image": image_path.name,
                    "Recognized Text": raw_text,
                    "Normalized Plate": normalized,
                    "Confidence": round(confidence, 4),
                    "Status": status,
                    "Details": details,
                }
            )
            LOGGER.info("%s -> %s (%s, confidence %.3f)", image_path.name, normalized or "no text", status, confidence)
        except Exception as exc:  # Keep one bad image from stopping the batch.
            LOGGER.exception("Failed to process %s", image_path.name)
            records.append(
                {
                    "Image": image_path.name,
                    "Recognized Text": "",
                    "Normalized Plate": "",
                    "Confidence": 0.0,
                    "Status": "ERROR",
                    "Details": str(exc),
                }
            )
    return records


def write_csv(records: Iterable[dict[str, str | float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Image", "Recognized Text", "Normalized Plate", "Confidence", "Status", "Details"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("plates"), help="Folder containing plate images")
    parser.add_argument("--registry-csv", type=Path, default=None, help="Optional CSV with a plate_number column")
    parser.add_argument("--output-csv", type=Path, default=Path("results/plate_results.csv"), help="CSV output path")
    parser.add_argument("--output-xlsx", type=Path, default=Path("results/plate_results.xlsx"), help="Excel output path; use --no-excel to skip")
    parser.add_argument("--no-excel", action="store_true", help="Do not write an Excel output file")
    parser.add_argument("--confidence-threshold", type=float, default=0.50, help="Minimum mean OCR confidence (0-1)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU in EasyOCR (requires compatible CUDA setup)")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")

    if not args.input_dir.is_dir():
        LOGGER.error("Input directory does not exist: %s", args.input_dir)
        return 2
    if not 0.0 <= args.confidence_threshold <= 1.0:
        LOGGER.error("Confidence threshold must be between 0 and 1.")
        return 2

    try:
        registry = load_registry(args.registry_csv)
    except (OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2

    images = [p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        LOGGER.warning("No supported images found in %s.", args.input_dir)
        return 0

    LOGGER.info("Initializing EasyOCR. The first run may download model weights.")
    reader = easyocr.Reader(["en"], gpu=args.gpu)
    records = process_images(args.input_dir, reader, registry, args.confidence_threshold)
    write_csv(records, args.output_csv)
    LOGGER.info("Wrote %d result(s) to %s.", len(records), args.output_csv)

    if not args.no_excel:
        try:
            import pandas as pd

            args.output_xlsx.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_excel(args.output_xlsx, index=False)
            LOGGER.info("Wrote Excel results to %s.", args.output_xlsx)
        except ImportError:
            LOGGER.warning("pandas/openpyxl are unavailable; CSV was written but Excel export was skipped.")
        except Exception:
            LOGGER.exception("Excel export failed; CSV results are still available.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
