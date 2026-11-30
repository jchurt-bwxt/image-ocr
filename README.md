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
| Qwen3-VL 30B-A3B Instruct (CPU) | Official 4-bit GGUF weights and vision projector through llama.cpp | Transcribes visible text and estimates line boxes. Requires local setup below. |
| Florence-2 large (CPU, max 120 s) | Native Florence-2 large-ft, about 770 million parameters; text and quadrilaterals from `<OCR_WITH_REGION>` | Larger model for comparison. CPU FP32, up to four threads; generative output can omit or invent characters and has no comparable OCR confidence score. |
| PaddleOCR PP-OCRv6 Medium (CPU) | Official PaddleOCR text detector and recognizer | Locates and reads text lines and reports their polygons and recognition scores. Optional installation below. |

Use **Compare all models** to measure performance on your images and hardware. The [earlier OCR benchmarks](benchmarks/README.md) and [Florence-2 measurements](benchmarks/LARGE_MODEL.md) record results from earlier model selections.

Florence downloads approximately **1.54 GB** of weights on first use and used about **4.8 GiB of process memory** in testing. Allow additional RAM for Python, the GUI, and the OS; 16 GB system RAM is recommended for this choice. Models run sequentially. The previous model is released when switching, and the large model runs in a separate process that can be terminated.

## PaddleOCR setup

From the repository folder, install the optional CPU dependencies in the same environment as the app. Use 64-bit Python 3.11 or 3.12 on Windows.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-paddle.txt
```

Restart the app and select **PaddleOCR PP-OCRv6 Medium (CPU)**. On first use, the app downloads about 139 MB from Hugging Face for the official [detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det) and [recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec). Subsequent runs reuse the cached model files and can run offline. Images are processed locally.

**Compare all models** includes PaddleOCR. If its optional dependencies are missing, the comparison records the installation error for PaddleOCR and reports the other models separately.

## Qwen3-VL setup

The app runs Qwen's [Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) using its [official GGUF release](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/tree/f54435e6cc31258f04b0969105c3f6badb197931) on CPU. The two files total about **19.3 GB**. Plan for **32 GB system RAM** and **25 GB free disk space** as a starting point. CPU processing time depends on the image and computer. Some images may reach the time limit on an i5.

1. Extract the [llama.cpp Windows CPU x64 archive](https://github.com/ggml-org/llama.cpp/releases/download/b12864/llama-b12864-bin-win-cpu-x64.zip). Keep `llama-server.exe` and its DLLs together. Linux and macOS users can use the corresponding CPU build from [the same release](https://github.com/ggml-org/llama.cpp/releases/tag/b12864).
2. Save both official GGUF downloads in the same folder with their original filenames. The default folder is `models/qwen3-vl-30b-a3b-instruct/` inside the repository.
   - Model weights (18.6 GB) — [Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/resolve/f54435e6cc31258f04b0969105c3f6badb197931/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf)
   - Vision projector (712 MB) — [mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF/resolve/f54435e6cc31258f04b0969105c3f6badb197931/mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf)
3. Open the app. In **Analysis settings**, use **Locate llama-server…** to select the extracted executable and **Locate Qwen model folder…** to select the folder containing both GGUF files. The app remembers both locations for future launches. Select **Qwen3-VL 30B-A3B Instruct (CPU)** and run analysis.

If you see **Missing Qwen3-VL files** and already downloaded the two files, use **Locate Qwen model folder…** to select their actual folder. Check that each download has completed and that its name matches step 2.

If the app reports that it could not find `llama-server.exe`, extract the entire CPU archive to a folder, then select the executable from that folder. Keep the DLLs next to it. You can check the extracted program from PowerShell with `& "C:\Tools\llama.cpp\llama-server.exe" --version`. Use your actual extraction path.

You can also configure and launch the app from PowerShell.

```powershell
$env:IMAGE_OCR_LLAMA_SERVER = "C:\Tools\llama.cpp\llama-server.exe"
$env:IMAGE_OCR_QWEN_MODEL_DIR = "C:\Models\qwen3-vl-30b-a3b-instruct"
.\.venv\Scripts\python.exe image_ocr_main.py
```

The app tries the saved locations first, then the environment variables above, then PATH for the executable or the repository's default model folder. Launch the app from the same PowerShell session to use its temporary settings.

Select **Qwen3-VL 30B-A3B Instruct (CPU)** in the GUI or pass `--ocr-profile qwen`. The app starts and stops its own llama.cpp process. The image stays on your computer. A complete local GGUF setup works without internet access.

## Desktop workflow

1. Click **Add images…** and select one or more PNG, JPEG, BMP, TIFF, or WebP files.
2. Choose **Search area**: whole image, rectangles, or triangles. Shape searches use OpenCV visible-contour detection. The object-prompt option and its model-folder/threshold controls have been removed.
3. Choose an **OCR model**, then click **Analyze all files** to use that model, or **Compare all models** to evaluate the four choices sequentially.
4. Select an image and model row to see its annotated preview, text, JSON, and timing. Qwen and Florence report confidence as unavailable. Qwen's boxes are estimates and text without a usable box still appears in the transcription.
5. Use **Copy extracted text** or **Export selected results…**. Single-model exports contain `annotated.png`, `results.json`, and `text.txt`. Comparisons contain `comparison.json` and output folders `baseline/`, `qwen/`, `large/`, and `paddle/` for successful runs. **Export all results…** writes the batch JSON used by `results_comparison.py`.

For multiple images, comparison processes all images with one model before switching models. This reuses its loaded weights within the batch. **Stop after current analysis** stops after the active model/image finishes. Closing the window stops the app's model processes.

The **Min. shape area (%)** value filters small outlines. For example, `0.1` means 0.1% of image area; the CLI equivalent is `--min-area-ratio 0.001`.

## Time comparison and processing limits

Each result reports:

- **Startup (s):** model loading/changeover and any first-use download. A reused model has approximately zero setup time.
- **Processing (s):** image processing, text localization, and recognition.
- **Total (s):** startup plus processing. File selection, common image decoding, preview rendering, and export are excluded from model-analysis comparisons.

The **Vision OCR limit (s)** defaults to **120** for Qwen and Florence and may be reduced. It applies to all crops from one image after the model is ready. When either vision model reaches the limit, the app ends its process, records `timeout`, and continues the comparison. Termination may add a few seconds of cleanup.

Startup has a separate ten-minute limit for both vision models. The Qwen download happens before launch. Timings include starting the server and loading the model, so a cold run can take longer than two minutes. Qwen and Florence each generate up to 512 output tokens per inference. Qwen also limits image resolution for CPU processing, which can affect small text on large images.

## Model sources and offline use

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

EasyOCR, Florence, and PaddleOCR downloads use the Python HTTPS transport. Florence resolves the pinned snapshot and loads its processor and weights locally. It can also use a downloaded snapshot via `IMAGE_OCR_LARGE_MODEL_DIR`. If package installation has a certificate error, you can supply your IT-approved bundle to pip with `--cert`. Qwen opens the two local GGUF files from the setup above.

## Optional command line

Run with no image argument for the GUI. Examples:

```powershell
python image_ocr_main.py sample_images/ocr_test_007.jpg --ocr-profile paddle
python image_ocr_main.py sample_images/ocr_test_007.jpg --ocr-profile qwen
python image_ocr_main.py sample_images/ocr_test_007.jpg --ocr-profile large --large-max-seconds 120
python image_ocr_main.py sample_images/ocr_test_007.jpg --compare-models --output-dir comparison
python image_ocr_main.py sample_images/ocr_test_007.jpg --mode rectangles --ocr-profile qwen
```

`--mode` accepts `all`, `rectangles`, or `triangles`. PaddleOCR, Qwen, Florence, and comparisons use the app's English setting and `--device auto` or `cpu`. EasyOCR supplies other language choices and CUDA support. Use `--ocr-profile qwen` in place of the former `enhanced` profile. Default exports go to `<image-stem>_results` beside the image.

## Validation and limitations

```powershell
python -m unittest discover -s tests -v
python benchmarks/evaluate_ocr.py --profile paddle --ids ocr_test_007 --output paddle_results.json
python benchmarks/evaluate_ocr.py --profile qwen --ids ocr_test_007 --output qwen_results.json
```

The benchmark uses the current human transcriptions in `labels/ocr_labels.txt` for scoring and records character error rate and timing. Use the standard benchmark command for Qwen because the `offline_evaluate.py` wrapper blocks even local loopback connections.

Review identifiers against the source image. Qwen and Florence can omit or invent characters, especially on faint engraving or glare. Compare against the human labels before using either for inspection.
