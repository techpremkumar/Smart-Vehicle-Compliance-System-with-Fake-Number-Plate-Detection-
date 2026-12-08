"""Unit tests for dependency-free plate compliance helpers."""

import unittest

from plate_utils import determine_status, normalize_plate


class NormalizePlateTests(unittest.TestCase):
    def test_removes_spaces_and_hyphens(self):
        self.assertEqual(normalize_plate("tn 09-ab 1234"), "TN09AB1234")

    def test_removes_symbols_and_preserves_alphanumeric(self):
        self.assertEqual(normalize_plate("TN@09/AB#1234"), "TN09AB1234")

    def test_empty_input_stays_empty(self):
        self.assertEqual(normalize_plate(" -- "), "")

    def test_missing_registry_value_stays_empty(self):
        self.assertEqual(normalize_plate(None), "")


class DetermineStatusTests(unittest.TestCase):
    def test_exact_registry_match_is_not_authenticity_claim(self):
        self.assertEqual(
            determine_status("TN09AB1234", 0.95, {"TN09AB1234"}, 0.5),
            "REGISTRY_MATCH",
        )

    def test_registry_mismatch_requires_review(self):
        self.assertEqual(
            determine_status("TN09AB1234", 0.95, {"TN09AB9999"}, 0.5),
            "REVIEW_REQUIRED",
        )

    def test_missing_registry_is_unverified(self):
        self.assertEqual(determine_status("TN09AB1234", 0.95, None, 0.5), "UNVERIFIED")

    def test_low_confidence_is_unverified(self):
        self.assertEqual(
            determine_status("TN09AB1234", 0.49, {"TN09AB1234"}, 0.5),
            "UNVERIFIED",
        )

    def test_empty_plate_is_unverified(self):
        self.assertEqual(determine_status("", 0.99, {"TN09AB1234"}, 0.5), "UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
