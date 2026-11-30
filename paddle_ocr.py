"""CPU OCR with the official PaddleOCR PP-OCRv6 detector and recognizer."""
from importlib.util import find_spec
import os
from pathlib import Path

import cv2

from ocr_network import configure_tls

DETECTOR = "PP-OCRv6_medium_det"
RECOGNIZER = "PP-OCRv6_medium_rec"
MODEL_REVISIONS = {
    DETECTOR: "8e0f56fb2ef86b461d99cfc7ac5c137738985f61",
    RECOGNIZER: "e5a92bcbc5cc1b494628e458d267778f0704fd7c",
}
MODEL_FILES = ("inference.json", "inference.yml", "inference.pdiparams")


def download_models() -> dict[str, str]:
    """Use Hugging Face for the two pinned inference models and reuse the local cache."""
    configure_tls()
    from huggingface_hub import snapshot_download

    directories = {}
    for model, revision in MODEL_REVISIONS.items():
        options = dict(
            repo_id=f"PaddlePaddle/{model}",
            revision=revision,
            allow_patterns=MODEL_FILES,
        )
        try:
            directory = snapshot_download(**options, local_files_only=True)
        except FileNotFoundError:
            directory = None
        if directory is None or not all(
            (Path(directory) / filename).is_file() for filename in MODEL_FILES
        ):
            directory = snapshot_download(**options)
        directories[model] = directory
    return directories


class PaddleOCRReader:
    def __init__(self) -> None:
        if find_spec("paddleocr") is None or find_spec("paddle") is None:
            raise RuntimeError(
                "PaddleOCR is optional. Install it with python -m pip install -r requirements-paddle.txt."
            )
        directories = download_models()
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        self.pipeline = PaddleOCR(
            engine="paddle",
            device="cpu",
            text_detection_model_name=DETECTOR,
            text_detection_model_dir=directories[DETECTOR],
            text_recognition_model_name=RECOGNIZER,
            text_recognition_model_dir=directories[RECOGNIZER],
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            cpu_threads=4,
        )

    def readtext(self, image, **_kwargs):
        # Shared readers receive RGB. PaddleOCR's NumPy input uses OpenCV's BGR order.
        result = self.pipeline.predict(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        return [
            (polygon, text, score)
            for page in result
            for polygon, text, score in zip(page["rec_polys"], page["rec_texts"], page["rec_scores"], strict=True)
        ]
