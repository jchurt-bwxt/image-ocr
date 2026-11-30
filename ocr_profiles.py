"""OCR choices shared by the desktop interface, CLI, and comparison runner."""

OCR_PROFILES = ("baseline", "qwen", "large", "paddle")
DEFAULT_OCR_PROFILE = "baseline"
VISION_PROFILES = ("qwen", "large")
CPU_PROFILES = (*VISION_PROFILES, "paddle")
PROFILE_LABELS = {
    "baseline": "EasyOCR (small / baseline)",
    "paddle": "PaddleOCR PP-OCRv6 Medium (CPU)",
    "qwen": "Qwen3-VL 30B-A3B Instruct (CPU)",
    "large": "Florence-2 large (CPU, max 120 s)",
}
