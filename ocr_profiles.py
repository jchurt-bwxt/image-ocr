"""OCR choices shared by the desktop interface, CLI, and comparison runner."""

OCR_PROFILES = ("baseline", "large", "paddle")
DEFAULT_OCR_PROFILE = "baseline"
CPU_PROFILES = ("large", "paddle")
PROFILE_LABELS = {
    "baseline": "EasyOCR (small / baseline)",
    "paddle": "PaddleOCR PP-OCRv6 Medium (CPU)",
    "large": "Florence-2 large (CPU, max 120 s)",
}
