"""OCR choices shared by the desktop interface, CLI, and comparison runner."""

OCR_PROFILES = ("baseline", "qwen", "large")
DEFAULT_OCR_PROFILE = "baseline"
VISION_PROFILES = ("qwen", "large")
PROFILE_LABELS = {
    "baseline": "EasyOCR (small / baseline)",
    "qwen": "Qwen3-VL 30B-A3B Instruct (CPU)",
    "large": "Florence-2 large (CPU, max 120 s)",
}
