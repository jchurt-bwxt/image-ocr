"""Local Qwen3-VL OCR through an app-owned llama.cpp CPU process."""
from __future__ import annotations

import atexit
import base64
import http.client
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time

from PIL import Image

MODEL_REPOSITORY = "Qwen/Qwen3-VL-30B-A3B-Instruct"
GGUF_REPOSITORY = MODEL_REPOSITORY + "-GGUF"
GGUF_REVISION = "f54435e6cc31258f04b0969105c3f6badb197931"
MODEL_FILE = "Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf"
PROJECTOR_FILE = "mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf"
DEFAULT_MODEL_DIRECTORY = Path(__file__).resolve().parent / "models" / "qwen3-vl-30b-a3b-instruct"
LLAMA_SERVER_FILENAME = "llama-server.exe" if os.name == "nt" else "llama-server"
HOST = "127.0.0.1"
MAX_IMAGE_EDGE = 2048
MAX_IMAGE_TOKENS = 1024
MAX_OUTPUT_TOKENS = 512
PROMPT = (
    "Transcribe only readable text in this image, one entry per line, in reading order. "
    "Preserve capitalization, spaces, and punctuation. Examine faint or engraved marks. "
    "Do not infer missing characters, translate, or describe the image. Return a JSON object "
    'with a "lines" array. Each entry has "text" and "bbox_2d": [left, top, right, bottom] '
    "as integers from 0 to 1000 relative to the full input image. Use null if you cannot "
    'locate a line. Return {"lines":[]} if no text is readable.'
)
OCR_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "bbox_2d": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                            {"type": "null"},
                        ],
                    },
                },
                "required": ["text", "bbox_2d"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["lines"],
    "additionalProperties": False,
}


def _files_in_directory(directory: Path) -> tuple[Path, Path]:
    files = directory / MODEL_FILE, directory / PROJECTOR_FILE
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing Qwen3-VL files in {directory}: {', '.join(missing)}.")
    for path in files:
        with path.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise RuntimeError(f"{path.name} is not a GGUF file. Download the actual binary from Hugging Face.")
    return files


def _settings_directory() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "ImageOCR"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "image-ocr"


def _read_path(setting: Path) -> str:
    try:
        return setting.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def _write_path(setting: Path, path: Path) -> None:
    setting.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=setting.parent) as directory:
        temporary = Path(directory) / setting.name
        temporary.write_text(str(path) + "\n", encoding="utf-8")
        temporary.replace(setting)


def _model_directory_file() -> Path:
    return _settings_directory() / "qwen-model-directory.txt"


def save_model_directory(folder: str) -> Path:
    """Persist a folder only after it contains both required GGUF files."""
    directory = Path(folder).expanduser().resolve()
    _files_in_directory(directory)
    _write_path(_model_directory_file(), directory)
    return directory


def model_files() -> tuple[Path, Path]:
    candidates = (
        _read_path(_model_directory_file()),
        os.environ.get("IMAGE_OCR_QWEN_MODEL_DIR"),
        str(DEFAULT_MODEL_DIRECTORY),
    )
    errors = []
    for candidate in dict.fromkeys(filter(None, candidates)):
        try:
            return _files_in_directory(Path(candidate).expanduser().resolve())
        except (OSError, RuntimeError) as exc:
            errors.append(str(exc))
    raise RuntimeError(
        "\n\n".join(errors)
        + "\n\nUse the two GGUF download links in the README. Keep both files in the same folder "
          "with their original filenames. Then click Locate Qwen model folder… in Analysis settings. "
          "For the CLI, you can also set IMAGE_OCR_QWEN_MODEL_DIR to that folder."
    )


def _server_path_file() -> Path:
    return _settings_directory() / "llama-server-path.txt"


def save_server_executable(filename: str) -> Path:
    """Remember the file selected by the user for desktop and CLI launches."""
    path = Path(filename).expanduser()
    if path.name.casefold() != LLAMA_SERVER_FILENAME.casefold() or not path.is_file():
        raise ValueError(f"Select {LLAMA_SERVER_FILENAME} from the extracted llama.cpp CPU archive.")
    path = path.resolve()
    _write_path(_server_path_file(), path)
    return path


def server_executable() -> str:
    saved = _read_path(_server_path_file())
    unavailable = []
    for candidate in (saved, os.environ.get("IMAGE_OCR_LLAMA_SERVER")):
        if not candidate:
            continue
        path = Path(candidate.strip().strip('"')).expanduser()
        if path.is_dir():
            path /= LLAMA_SERVER_FILENAME
        if path.is_file():
            return str(path.resolve())
        unavailable.append(str(path))
    on_path = shutil.which(LLAMA_SERVER_FILENAME)
    if on_path:
        return str(Path(on_path).resolve())

    detail = "\n\nCould not find: " + ", ".join(unavailable) if unavailable else ""
    raise RuntimeError(
        f"Qwen3-VL could not find {LLAMA_SERVER_FILENAME}. "
        "Extract the llama.cpp CPU archive linked in the README. Keep the executable and its bundled libraries together. "
        f"In Analysis settings, click Locate llama-server… and select {LLAMA_SERVER_FILENAME}. "
        "For PowerShell or the CLI, set IMAGE_OCR_LLAMA_SERVER to the full executable path."
        + detail
    )


def _polygon(box, size):
    if (
        not isinstance(box, list) or len(box) != 4
        or any(type(value) is not int or not 0 <= value <= 1000 for value in box)
        or box[0] >= box[2] or box[1] >= box[3]
    ):
        return None
    width, height = size
    left, top, right, bottom = (value * scale / 1000 for value, scale in zip(box, (width, height, width, height)))
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _ocr_lines(completion: dict, size: tuple[int, int]) -> tuple[list[tuple], dict]:
    finish_reason = None
    try:
        choice = completion["choices"][0]
        finish_reason = choice.get("finish_reason")
        raw = choice["message"]["content"]
        response = json.loads(raw)["lines"]
        if not isinstance(response, list):
            raise ValueError("expected a list of text lines")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        if finish_reason == "length":
            raise RuntimeError("Qwen3-VL reached its output token limit before finishing the OCR response. Try a smaller crop.") from exc
        raise RuntimeError("Qwen3-VL did not return a valid OCR response.") from exc
    lines = []
    for entry in response:
        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
            raise RuntimeError("Qwen3-VL returned an invalid OCR line.")
        if entry["text"].strip():
            lines.append((_polygon(entry.get("bbox_2d"), size), entry["text"], None))
    return lines, {
        "raw_generation": raw,
        "token_limit_reached": finish_reason == "length",
        "unlocalized_text_lines": sum(polygon is None for polygon, _, _ in lines),
    }


class QwenOCRReader:
    """Keep the vision model loaded across images and terminate it on timeout."""
    supports_deadline = True

    def __init__(self, startup_timeout: float = 600) -> None:
        executable = server_executable()
        model, projector = model_files()
        self._process = None
        self._log = None
        self._lock = threading.Lock()
        self._closed = False
        self._alias = "image-ocr-qwen-" + secrets.token_hex(8)
        self._api_key = secrets.token_urlsafe(24)
        self.last_details: dict = {}
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((HOST, 0))
            self._port = listener.getsockname()[1]
        threads = str(min(4, os.cpu_count() or 2))
        command = [
            executable, "--model", str(model), "--mmproj", str(projector),
            "--host", HOST, "--port", str(self._port), "--alias", self._alias,
            "--api-key", self._api_key, "--no-webui",
            "--n-gpu-layers", "0", "--no-mmproj-offload",
            "--threads", threads, "--threads-batch", threads,
            "--ctx-size", "4096", "--parallel", "1",
            "--image-max-tokens", str(MAX_IMAGE_TOKENS), "--log-verbosity", "2",
        ]
        # Keep other llama.cpp presets from overriding local CPU settings.
        environment = {
            key: value for key, value in os.environ.items()
            if not key.startswith("LLAMA_ARG_") and key not in {"LLAMA_API_KEY", "MTMD_BACKEND_DEVICE"}
        }
        atexit.register(self.close)
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Qwen3-VL startup was closed.")
                self._log = tempfile.TemporaryFile()
                self._process = subprocess.Popen(
                    command, env=environment, stdin=subprocess.DEVNULL,
                    stdout=self._log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            self._wait_until_ready(startup_timeout)
        except BaseException:
            self.close()
            raise

    def _request(self, path: str, timeout: float, payload: dict | None = None) -> tuple[int, dict]:
        # A direct loopback connection does not use a system proxy or follow redirects.
        connection = http.client.HTTPConnection(HOST, self._port, timeout=timeout)
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            if payload is None:
                connection.request("GET", path, headers=headers)
            else:
                headers["Content-Type"] = "application/json"
                connection.request("POST", path, json.dumps(payload).encode("utf-8"), headers)
            with connection.getresponse() as response:
                raw = response.read(1024 * 1024)
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = {}
                return response.status, body if isinstance(body, dict) else {}
        finally:
            connection.close()

    def _wait_until_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            if self._process.poll() is not None:
                self._log.seek(0, os.SEEK_END)
                self._log.seek(max(0, self._log.tell() - 1600))
                tail = self._log.read().decode(errors="replace").strip()
                raise RuntimeError(
                    "llama-server exited before loading Qwen3-VL. Check the two GGUF files, "
                    "available memory, and the llama.cpp version from the README."
                    + (f"\n\n{tail}" if tail else "")
                )
            try:
                status, _ = self._request("/health", min(1.0, remaining))
                if status == 200:
                    status, models = self._request("/v1/models", min(1.0, max(0.01, deadline - time.monotonic())))
                    if status == 200 and any(row.get("id") == self._alias for row in models.get("data", [])):
                        return
            except (OSError, http.client.HTTPException):
                pass  # The child may still be starting or loading the model.
            time.sleep(0.1)
        raise TimeoutError(f"Qwen3-VL startup exceeded {timeout:g} seconds. Check available RAM and disk speed.")

    def readtext(self, image, *, timeout: float = 120, **_kwargs) -> list[tuple]:
        if self._closed or self._process.poll() is not None:
            raise RuntimeError("Qwen3-VL is no longer running. Start another analysis to reload it.")
        deadline = time.monotonic() + timeout
        picture = Image.fromarray(image).convert("RGB")
        source_size = picture.size
        picture.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
        with BytesIO() as encoded:
            picture.save(encoded, format="PNG")
            data_url = "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
        payload = {
            "model": self._alias,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": PROMPT},
            ]}],
            "response_format": {"type": "json_object", "schema": OCR_SCHEMA},
            "temperature": 0,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "stream": False,
            "cache_prompt": False,
        }
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            status, response = self._request("/v1/chat/completions", remaining, payload)
            if time.monotonic() >= deadline:
                raise TimeoutError
        except TimeoutError as exc:
            self.close()
            raise TimeoutError("Qwen3-VL reached its image processing time limit. The model process was stopped.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Could not read from the local Qwen3-VL process: {exc}") from exc
        if status != 200:
            error = response.get("error")
            detail = error.get("message", "") if isinstance(error, dict) else ""
            raise RuntimeError(f"Qwen3-VL inference failed (HTTP {status}). {detail}".rstrip())
        lines, details = _ocr_lines(response, source_size)
        self.last_details = {
            "model": MODEL_REPOSITORY, "backend": "llama.cpp CPU",
            "gguf_repository": GGUF_REPOSITORY, "model_files": [MODEL_FILE, PROJECTOR_FILE],
            "reference_gguf_revision": GGUF_REVISION,
            "server_build": response.get("system_fingerprint"),
            "input_image_size": list(picture.size), "max_image_tokens": MAX_IMAGE_TOKENS,
            "max_new_tokens": MAX_OUTPUT_TOKENS, "confidence_available": False, **details,
        }
        return lines

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            try:
                if self._process is not None:
                    if self._process.poll() is None:
                        self._process.terminate()
                    try:
                        self._process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=2)
            finally:
                if self._log is not None:
                    self._log.close()
