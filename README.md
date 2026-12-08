# Smart Vehicle Compliance & Number Plate Detection

A Python/OpenCV prototype for detecting vehicle number plates from a webcam, saving plate crops, extracting text with EasyOCR, and comparing recognized plate numbers against an optional trusted registration dataset.

> **Important:** OCR output is not proof that a vehicle or number plate is genuine. An unreadable plate is marked `UNVERIFIED`, not `FAKE`. A mismatch against a supplied registry is a review flag and must be verified against an authoritative source.

## Features

- Live number-plate region detection using an OpenCV Haar cascade.
- Save the currently selected plate crop from the webcam.
- Batch OCR over images in a configurable directory.
- Normalize recognized text for more consistent comparison.
- Optional trusted-registration CSV lookup.
- Export structured results to CSV and Excel (Excel is optional).
- Clear handling for missing models, unavailable cameras, unreadable images, and OCR failures.
- Unit tests for normalization and conservative registry decisions.
- Unit-tested normalization and conservative registry-review rules.

## Repository layout

```text
.
├── model/
│   └── haarcascade_russian_plate_number.xml  # bundled OpenCV cascade
├── plates/                                   # saved plate crops / input images
├── number_plate.py                           # webcam detection and capture
├── exp.py                                    # batch OCR and compliance checks
├── plate_utils.py                            # dependency-free normalization and status rules
├── tests/test_plate_utils.py                  # unit tests
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- A working webcam for live capture
- The bundled Haar cascade XML file at `model/haarcascade_russian_plate_number.xml`
- EasyOCR model weights are downloaded by EasyOCR on first use and may require an internet connection.

Install dependencies:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Model provenance

The Haar cascade model is provided by the OpenCV project from its `4.x/data/haarcascades/haarcascade_russian_plate_number.xml` distribution.

## 1. Capture plate images

```bash
python number_plate.py --camera 0 --output-dir plates
```

Press **S** to save the best detected plate crop and **Q** to quit. The script stores cropped plate regions rather than the full webcam frame.

Useful options:

```bash
python number_plate.py --help
```

## 2. Run OCR and compliance lookup

Process all supported images in the input folder:

```bash
python exp.py --input-dir plates --output-csv results/plate_results.csv --output-xlsx results/plate_results.xlsx
```

To compare against a locally maintained registration dataset, provide a CSV containing a `plate_number` column:

```bash
python exp.py --input-dir plates --registry-csv data/registered_vehicles.csv
```

Example registry CSV:

```csv
plate_number
TN09AB1234
KA01CD5678
```

The registry is a user-provided reference dataset, not a live government database. Keep it current and handle it in accordance with applicable privacy and data-protection requirements.

## Result statuses

| Status | Meaning |
|---|---|
| `REGISTRY_MATCH` | Normalized OCR text exactly matches a row in the supplied registry; this is not proof of authenticity |
| `REVIEW_REQUIRED` | OCR produced text, but no exact match was found in the supplied registry |
| `UNVERIFIED` | No registry was supplied or OCR could not confidently read a plate |
| `ERROR` | An image could not be read or processed |

Without a registry, readable OCR results remain `UNVERIFIED`. A registry mismatch is not by itself evidence of fraud.

## Configuration

Paths can be passed with command-line arguments; no developer-specific absolute paths are embedded in the scripts. The webcam cascade path can be overridden with `--cascade`.

## Limitations

- Haar cascade detection is a baseline detector and can miss plates under poor lighting, unusual angles, motion blur, or non-matching plate styles.
- OCR accuracy depends on image quality, character spacing, fonts, and regional plate formats.
- Exact string matching does not account for OCR substitutions such as O/0 or I/1; fuzzy matching should only be introduced with review safeguards.
- The project does not currently validate vehicle documents, insurance, tax, pollution certificates, or live registration status.
- No trained fake-plate classifier is included in this repository. Do not describe the current prototype as reliably detecting counterfeit plates without a validated dataset and evaluation.

## Suggested next steps

1. Add a labeled dataset and evaluate detection/OCR precision, recall, and character error rate.
2. Replace or benchmark the Haar cascade against a modern object detector.
3. Add a review workflow for low-confidence OCR and registry mismatches.
4. Add tests with representative images and mocked camera/OCR dependencies.
5. Integrate only an authorized, reliable registration data source before making compliance claims.
6. Keep automated test coverage around parsing, OCR thresholds, registry lookups, and error paths.

## Responsible use

Use camera feeds and registration data only with appropriate authorization. Minimize retention of plate images and recognition results, restrict access, and comply with local laws and organizational policies.
