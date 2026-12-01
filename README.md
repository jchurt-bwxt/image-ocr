# Image OCR

A local desktop application for selecting images, extracting text, and comparing OCR models. Read an entire image or restrict analysis to OpenCV-detected rectangles or triangles. Each OCR model locates text and reads its detected regions. No training is required.

## Install and launch

Python 3.11 or 3.12 is recommended. In PowerShell, from the repository folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe image_ocr_main.py
```

For an existing installation, pull the changes and rerun `pip install -r requirements.txt` in its environment. This release pins Transformers 4.57.6 for native Florence-2 loading. You can double-click `launch_gui.bat` after setting up the repository's `.venv`. On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/python`; some Linux distributions also require the `python3-tk` system package.

## OCR choices

| GUI choice | Implementation | Purpose and limits |
| --- | --- | --- |
| EasyOCR (small / baseline) | CRAFT detector and English CRNN recognizer | Default OCR. Supports other EasyOCR languages and compatible CUDA installations. |
| RapidOCR PP-OCRv6 Medium (enhanced, CPU) | PP-OCRv6 detector and recognizer with an orientation classifier, using ONNX Runtime | Runs OCR on the original image and two contrast-enhanced versions for faint markings. Exports the selected text, polygons, confidence, and all three candidates. |
| Florence-2 large (CPU, max 120 s) | Native Florence-2 large-ft, about 770 million parameters; text and quadrilaterals from `<OCR_WITH_REGION>` | Larger model for comparison. CPU FP32, up to four threads; generative output can omit or invent characters and has no comparable OCR confidence score. |
| PaddleOCR PP-OCRv6 Medium (CPU) | Official PaddleOCR text detector and recognizer | Locates and reads text lines and reports their polygons and recognition scores. Optional installation below. |

Use **Compare all models** to measure performance on your images and hardware. The [earlier OCR benchmarks](benchmarks/README.md) and [Florence-2 measurements](benchmarks/LARGE_MODEL.md) record results from earlier model selections.

For all four models in an existing base Python 3.12 installation on Windows, run these commands from the repository folder. `requirements-paddle.txt` includes the base requirements and RapidOCR.

```powershell
py -3.12 -m pip install -r requirements-paddle.txt
py -3.12 image_ocr_main.py
```

Florence downloads approximately **1.54 GB** of weights on first use and used about **4.8 GiB of process memory** in testing. Allow additional RAM for Python, the GUI, and the OS; 16 GB system RAM is recommended for this choice. Models run sequentially. The previous model is released when switching, and the large model runs in a separate process that can be terminated.

## PaddleOCR setup

From the repository folder, install the optional CPU dependencies in the same environment as the app. Use 64-bit Python 3.11 or 3.12 on Windows.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-paddle.txt
```

Restart the app and select **PaddleOCR PP-OCRv6 Medium (CPU)**. On first use, the app downloads about 139 MB from Hugging Face for the official [detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det) and [recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec). Subsequent runs reuse the cached model files and can run offline. Images are processed locally.

**Compare all models** includes PaddleOCR. If its optional dependencies are missing, the comparison records the installation error for PaddleOCR and reports the other models separately.

## Desktop workflow

1. Click **Add images…** and select one or more PNG, JPEG, BMP, TIFF, or WebP files.
2. Choose **Search area**: whole image, rectangles, or triangles. Shape searches use OpenCV visible-contour detection. The object-prompt option and its model-folder/threshold controls have been removed.
3. Choose an **OCR model**, then click **Analyze all files** to use that model, or **Compare all models** to evaluate all four choices sequentially.
4. Select an image and model row to see its annotated preview, text, JSON, and timing. Florence-2 reports confidence as unavailable.
5. Use **Copy extracted text** or **Export selected results…**. Single-model exports contain `annotated.png`, `results.json`, and `text.txt`. Comparisons contain `comparison.json` and output folders `baseline/` (EasyOCR), `enhanced/` (RapidOCR), `large/` (Florence-2), and `paddle/` (PaddleOCR) for successful runs. **Export all results…** writes the batch JSON used by `results_comparison.py`.

For multiple images, comparison processes all images with one model before switching models. This reuses its loaded weights within the batch. **Stop after current analysis** stops after the active model/image finishes. Closing the window stops the app's model processes.

The **Min. shape area (%)** value filters small outlines. For example, `0.1` means 0.1% of image area; the CLI equivalent is `--min-area-ratio 0.001`.

## Time comparison and processing limits

Each result reports:

- **Startup (s):** model loading/changeover and any first-use download. A reused model has approximately zero setup time.
- **Processing (s):** image processing, text localization, and recognition.
- **Total (s):** startup plus processing. File selection, common image decoding, preview rendering, and export are excluded from model-analysis comparisons.

The **Florence-2 limit (s)** defaults to **120** and may be reduced. It applies to all crops from one image after the model is ready. When Florence-2 reaches the limit, the app ends its process, records `timeout`, and continues the comparison. Termination may add a few seconds of cleanup.

Florence-2 startup has a separate ten-minute limit. Timings include loading the model, so a cold run can take longer than two minutes. Florence-2 generates up to 512 output tokens per inference.

## Model sources and offline use

RapidOCR checks its local cache first. On first use it downloads about 133 MiB of ONNX weights from a pinned Hugging Face mirror and verifies each file against its SHA-256 hash. The Windows cache is `%LOCALAPPDATA%\ImageOCR\models`. You can point `IMAGE_OCR_MODEL_CACHE` at an existing folder containing the three files. Once cached, RapidOCR can run offline. The [model manifest](benchmarks/model_manifest.json) lists the filenames, hashes, and download links.

The large model is the native Transformers-compatible [florence-community/Florence-2-large-ft](https://huggingface.co/florence-community/Florence-2-large-ft), pinned to revision `26b734a54fdfbf9c398351eedfabb7f27fc470b7`. It uses SafeTensors and `trust_remote_code=False`. Hugging Face manages its normal download cache. To use a complete downloaded snapshot, set `IMAGE_OCR_LARGE_MODEL_DIR` to its folder; include the model, configuration, processor, and tokenizer files. Local-folder loading does not download files. The [large-model manifest](benchmarks/large_model_manifest.json) records the source, weight hash, and license.

EasyOCR downloads separate model files on its first use. All models run inference on your computer once their model files are available.

## HTTPS certificates on managed Windows networks

An error such as `CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate` occurs during the download, before OCR inference. An enterprise proxy/security tool may present a certificate trusted by Windows but absent from Python's bundled CA list. The application now uses `truststore` to validate against operating-system trust, including the Windows certificate store. Install the updated requirements and restart the application:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade -r requirements.txt
.\.venv\Scripts\python.exe ocr_network.py --check
.\.venv\Scripts\python.exe image_ocr_main.py
```

The check verifies access to a small pinned Hugging Face configuration file with both download clients; it does not download the large weights or upload images. If the approved issuer is missing from Windows too, ask IT to install the organization's root/intermediate CA or provide an approved **PEM CA bundle**. You can then launch from the same PowerShell session:

```powershell
$env:IMAGE_OCR_CA_BUNDLE = "C:\certs\company-ca-bundle.pem"
.\.venv\Scripts\python.exe ocr_network.py --check
.\.venv\Scripts\python.exe image_ocr_main.py
```

The path is an example; use the real bundle supplied by IT. This setting only applies to the current process and its children. A separately double-clicked launcher does not inherit a temporary PowerShell setting. CA precedence is `IMAGE_OCR_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, then `SSL_CERT_FILE`; the selected valid PEM bundle is applied consistently to Requests and urllib. Invalid/missing files fail with an explanation. Certificate-chain and hostname verification remain enabled, and the application does not modify the machine's certificate store.

EasyOCR, RapidOCR, Florence-2, and PaddleOCR downloads use the Python HTTPS transport. Florence resolves the pinned snapshot and loads its processor and weights locally. It can also use a downloaded snapshot via `IMAGE_OCR_LARGE_MODEL_DIR`. If package installation has a certificate error, you can supply your IT-approved bundle to pip with `--cert`.

## Optional command line

Run with no image argument for the GUI. Examples:

```powershell
python image_ocr_main.py sample_images/ocr_test_007.jpg --ocr-profile rapid
python image_ocr_main.py sample_images/ocr_test_007.jpg --ocr-profile paddle
python image_ocr_main.py sample_images/ocr_test_007.jpg --ocr-profile large --large-max-seconds 120
python image_ocr_main.py sample_images/ocr_test_007.jpg --compare-models --output-dir comparison
python image_ocr_main.py sample_images/ocr_test_007.jpg --mode rectangles --ocr-profile paddle
```

`--mode` accepts `all`, `rectangles`, or `triangles`. RapidOCR, PaddleOCR, Florence-2, and comparisons use the app's English setting and `--device auto` or `cpu`. EasyOCR supplies other language choices and CUDA support. RapidOCR accepts either `rapid` or its original name `enhanced` and writes the profile ID `enhanced` so you can compare with previous runs. Default exports go to `<image-stem>_results` beside the image.

## Validation and limitations

```powershell
python -m unittest discover -s tests -v
python benchmarks/evaluate_ocr.py --profile rapid --ids ocr_test_007 --output rapid_results.json
python benchmarks/evaluate_ocr.py --profile paddle --ids ocr_test_007 --output paddle_results.json
```

The benchmark uses the current human transcriptions in `labels/ocr_labels.txt` for scoring and records character error rate and timing.

Review identifiers against the source image. Florence-2 can omit or invent characters, especially on faint engraving or glare. Compare the OCR results against the human labels before using them for inspection.
