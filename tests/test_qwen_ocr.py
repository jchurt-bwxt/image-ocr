"""Qwen setup and response validation without downloading model weights."""
from io import BytesIO
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import qwen_ocr


def completion(content, finish_reason="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


class QwenSetupTests(unittest.TestCase):
    def test_local_model_requires_binary_weights_and_matching_vision_file(self):
        with tempfile.TemporaryDirectory(prefix="Image OCR ") as directory, patch.dict(
            "os.environ", {"IMAGE_OCR_QWEN_MODEL_DIR": directory}
        ), patch("qwen_ocr._settings_directory", return_value=Path(directory) / "settings"), patch(
            "qwen_ocr.DEFAULT_MODEL_DIRECTORY", Path(directory) / "default"
        ):
            model = Path(directory) / qwen_ocr.MODEL_FILE
            projector = Path(directory) / qwen_ocr.PROJECTOR_FILE
            model.write_bytes(b"GGUF")
            with self.assertRaisesRegex(RuntimeError, "Missing Qwen3-VL files.*mmproj"):
                qwen_ocr.model_files()
            projector.write_text("version https://git-lfs.github.com/spec/v1")
            with self.assertRaisesRegex(RuntimeError, "not a GGUF file"):
                qwen_ocr.model_files()
            projector.write_bytes(b"GGUF")
            self.assertEqual(qwen_ocr.model_files(), (model.resolve(), projector.resolve()))

    def test_saves_valid_folder_and_keeps_it_when_an_incomplete_folder_is_selected(self):
        with tempfile.TemporaryDirectory(prefix="Qwen folder ") as directory:
            root = Path(directory)
            saved = root / "GGUF files"
            fallback = root / "Default model"
            incomplete = root / "Partial download"
            for folder in (saved, fallback, incomplete):
                folder.mkdir()
                (folder / qwen_ocr.MODEL_FILE).write_bytes(b"GGUF")
            for folder in (saved, fallback):
                (folder / qwen_ocr.PROJECTOR_FILE).write_bytes(b"GGUF")
            with patch("qwen_ocr._settings_directory", return_value=root / "settings"), patch(
                "qwen_ocr.DEFAULT_MODEL_DIRECTORY", fallback
            ), patch.dict("os.environ", {"IMAGE_OCR_QWEN_MODEL_DIR": ""}):
                self.assertEqual(qwen_ocr.save_model_directory(str(saved)), saved.resolve())
                with self.assertRaisesRegex(RuntimeError, qwen_ocr.PROJECTOR_FILE):
                    qwen_ocr.save_model_directory(str(incomplete))
                self.assertEqual(tuple(path.parent for path in qwen_ocr.model_files()), (saved.resolve(),) * 2)
                (saved / qwen_ocr.PROJECTOR_FILE).unlink()
                self.assertEqual(tuple(path.parent for path in qwen_ocr.model_files()), (fallback.resolve(),) * 2)

    def test_missing_executable_points_to_windows_setup(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"IMAGE_OCR_LLAMA_SERVER": ""}
        ), patch("qwen_ocr.shutil.which", return_value=None), patch(
            "qwen_ocr._server_path_file", return_value=Path(directory) / "setting.txt"
        ):
            with self.assertRaisesRegex(RuntimeError, "Locate llama-server"):
                qwen_ocr.QwenOCRReader()

    def test_selected_executable_is_saved_and_replaces_a_stale_choice(self):
        with tempfile.TemporaryDirectory(prefix="Qwen setup ") as directory:
            root = Path(directory)
            setting = root / "profile" / "llama-server-path.txt"
            setting.parent.mkdir()
            setting.write_text(str(root / "unavailable" / "llama-server"), encoding="utf-8")
            old = root / "old" / qwen_ocr.LLAMA_SERVER_FILENAME
            old.parent.mkdir()
            old.touch()
            selected = root / "Extracted CPU build" / qwen_ocr.LLAMA_SERVER_FILENAME
            selected.parent.mkdir()
            selected.touch()
            with patch("qwen_ocr._server_path_file", return_value=setting), patch.dict(
                "os.environ", {"IMAGE_OCR_LLAMA_SERVER": str(old.parent)}
            ):
                self.assertEqual(qwen_ocr.server_executable(), str(old.resolve()))
                with self.assertRaisesRegex(ValueError, "extracted llama.cpp CPU archive"):
                    qwen_ocr.save_server_executable(str(selected.parent))
                qwen_ocr.save_server_executable(str(selected))
                self.assertEqual(qwen_ocr.server_executable(), str(selected.resolve()))
                selected.unlink()
                self.assertEqual(qwen_ocr.server_executable(), str(old.resolve()))


class QwenResponseTests(unittest.TestCase):
    def test_normalized_boxes_scale_to_image_and_invalid_boxes_keep_text(self):
        content = json.dumps({"lines": [
            {"text": "0O-001 A", "bbox_2d": [125, 200, 850, 800]},
            {"text": "Café42", "bbox_2d": [550, 30, 25, 50]},
            {"text": " ", "bbox_2d": None},
        ]})
        lines, details = qwen_ocr._ocr_lines(completion(content), (400, 120))
        self.assertEqual(lines, [
            ([[50, 24], [340, 24], [340, 96], [50, 96]], "0O-001 A", None),
            (None, "Café42", None),
        ])
        self.assertEqual(details["unlocalized_text_lines"], 1)
        self.assertEqual(details["raw_generation"], content)

    def test_truncated_json_is_reported_as_error(self):
        with self.assertRaisesRegex(RuntimeError, "output token limit"):
            qwen_ocr._ocr_lines(completion('{"lines":[', "length"), (40, 40))
        with self.assertRaisesRegex(RuntimeError, "valid OCR response"):
            qwen_ocr._ocr_lines(completion('{"wrong":[]}', "stop"), (40, 40))
        self.assertEqual(qwen_ocr._ocr_lines(completion('{"lines":[]}'), (40, 40))[0], [])

    def reader(self):
        reader = qwen_ocr.QwenOCRReader.__new__(qwen_ocr.QwenOCRReader)
        reader._process = Mock()
        reader._process.poll.return_value = None
        reader._closed = False
        reader._alias = "test-local-model"
        reader.close = Mock()
        return reader

    def test_request_contains_the_image_and_result_coordinates_use_original_size(self):
        reader = self.reader()
        reader._request = Mock(return_value=(200, completion('{"lines":[{"text":"Z7","bbox_2d":[100,100,900,900]}]}')))
        image = np.zeros((50, 4096, 3), dtype=np.uint8)
        lines = reader.readtext(image)
        path, timeout, payload = reader._request.call_args.args
        self.assertEqual(path, "/v1/chat/completions")
        self.assertGreater(timeout, 0)
        url = payload["messages"][0]["content"][0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as resized:
            self.assertEqual(resized.size, (2048, 25))
        self.assertEqual(lines[0][0][0], [409.6, 5.0])

    def test_timeout_closes_the_model_process(self):
        reader = self.reader()
        reader._request = Mock(side_effect=TimeoutError)
        with self.assertRaisesRegex(TimeoutError, "model process was stopped"):
            reader.readtext(np.zeros((32, 64, 3), dtype=np.uint8), timeout=0.5)
        reader.close.assert_called_once_with()
