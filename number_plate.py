"""Live number-plate detection and crop capture using OpenCV.

Press S to save the currently detected plate crop. Press Q to quit.
The cascade model is a baseline detector; it does not establish authenticity.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2


LOGGER = logging.getLogger("number_plate")
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument(
        "--cascade",
        type=Path,
        default=Path("model") / "haarcascade_russian_plate_number.xml",
        help="Path to the OpenCV Haar cascade XML file",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("plates"), help="Directory for saved plate crops")
    parser.add_argument("--width", type=int, default=640, help="Requested camera frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested camera frame height")
    parser.add_argument("--min-area", type=int, default=500, help="Minimum detected plate area in pixels")
    parser.add_argument("--scale-factor", type=float, default=1.1, help="Cascade scale factor (must be > 1)")
    parser.add_argument("--min-neighbors", type=int, default=4, help="Cascade minimum neighbors")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")

    if args.min_area <= 0 or args.width <= 0 or args.height <= 0:
        LOGGER.error("Width, height, and minimum area must be positive.")
        return 2
    if args.scale_factor <= 1:
        LOGGER.error("Scale factor must be greater than 1.")
        return 2
    if args.min_neighbors < 0:
        LOGGER.error("Minimum neighbors cannot be negative.")
        return 2
    if not args.cascade.is_file():
        LOGGER.error("Cascade model not found: %s", args.cascade)
        LOGGER.error("Place the Haar cascade XML file in model/ or pass --cascade.")
        return 2

    detector = cv2.CascadeClassifier(str(args.cascade))
    if detector.empty():
        LOGGER.error("OpenCV could not load cascade model: %s", args.cascade)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        LOGGER.error("Could not open camera index %s.", args.camera)
        camera.release()
        return 1

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    saved_count = 0
    latest_crop = None
    try:
        LOGGER.info("Camera started. Press S to save a detected crop; Q to quit.")
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                LOGGER.warning("Camera frame could not be read; stopping capture.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = detector.detectMultiScale(
                gray,
                scaleFactor=args.scale_factor,
                minNeighbors=args.min_neighbors,
                minSize=(30, 15),
            )

            latest_crop = None
            largest_area = 0
            for x, y, width, height in detections:
                area = int(width) * int(height)
                if area < args.min_area:
                    continue

                crop = frame[y : y + height, x : x + width]
                if crop.size == 0:
                    continue
                if area > largest_area:
                    largest_area = area
                    latest_crop = crop.copy()

                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    "Candidate plate",
                    (x, max(y - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            if latest_crop is not None:
                cv2.putText(frame, "S: save best candidate", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Plate candidate", latest_crop)

            cv2.imshow("Number plate detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                if latest_crop is None:
                    LOGGER.warning("No plate candidate is available to save.")
                    continue

                output_path = args.output_dir / f"plate_{saved_count:04d}.jpg"
                if cv2.imwrite(str(output_path), latest_crop):
                    LOGGER.info("Saved plate crop: %s", output_path)
                    saved_count += 1
                else:
                    LOGGER.error("Could not write image to %s.", output_path)
    except KeyboardInterrupt:
        LOGGER.info("Capture interrupted by user.")
    finally:
        camera.release()
        cv2.destroyAllWindows()

    LOGGER.info("Capture finished. Saved %d plate crop(s).", saved_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
