"""OCR choices shared by the desktop interface, CLI, and comparison runner."""

OCR_PROFILES = ("baseline", "enhanced", "large", "paddle")
DEFAULT_OCR_PROFILE = "baseline"
CPU_PROFILES = ("enhanced", "large", "paddle")
PROFILE_LABELS = {
    "baseline": "EasyOCR (small / baseline)",
    "enhanced": "RapidOCR PP-OCRv6 Medium (enhanced, CPU)",
    "paddle": "PaddleOCR PP-OCRv6 Medium (CPU)",
    "large": "Florence-2 large (CPU, max 120 s)",
}


def parse_profile(value: str) -> str:
    """Keep the original RapidOCR profile ID in results for either CLI spelling."""
    return "enhanced" if value == "rapid" else value
